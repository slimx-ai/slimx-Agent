"""The reference objective host: the seams a standalone run needs, over the reference stores.

:class:`ReferenceHost` supplies the mandate, guidance from a :class:`GuidanceInbox`, the
transcript (each settled action's stored observation text) and the **finish check**. With a
check command configured, a finish is verified by running exactly that command on the
workspace as it is: the host queues its own ``finish_check`` action (so the mandate judges it and
the decider sees its output; the check is not an allowed command prefix, so nothing can be
appended to it) and defers the verdict; the next finish on an unchanged workspace is accepted
when the check passed and rejected when it failed. Without a check, a finish is accepted on the
decider's word, and the outcome says so.

:class:`StoreSink` is the proposal sink: proposals become new pending steps, in order.
"""

from __future__ import annotations

import hashlib
import os
import shlex
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from slimx_agent import contracts
from slimx_agent.actions import WRITE, ActionDescriptor, EffectLevel, Idempotency
from slimx_agent.capabilities.base import ObservationSink, Pack
from slimx_agent.capabilities.command import (
    DEFAULT_WALL_SECONDS,
    RUNNER_FAULT,
    CommandMemory,
    CommandRequest,
    CommandRunner,
    run_observed,
    runs_isolated,
)
from slimx_agent.capabilities.workspace import SKIPPED_DIRECTORIES, Workspace
from slimx_agent.mandate import Mandate
from slimx_agent.native.ports import OBSERVATION_REF, ObservationReader, WorkspaceView
from slimx_agent.objective import (
    MAX_OBSERVATION_TEXT,
    BaseObjectiveHost,
    Decision,
    FinishVerdict,
    Guidance,
    LeaseLost,
    Observation,
    Proposal,
    Usage,
)
from slimx_agent.reference.state import GuidanceInbox, UsageMeter
from slimx_agent.reference.store import InMemoryRunStore, RunRecord, StepRecord

ORIGIN_CHECK: Final = "check"
FINISH_CHECK: Final = "finish_check"
# The grant every command-running action needs (the contract's run_command grant).
COMMAND_GRANT: Final = "code_write"
_SETTLED: Final = frozenset({"completed", "failed", "skipped"})


def workspace_digest(workspace: Workspace) -> str:
    """A digest of every file's path and content (metadata directories excluded), so the host can
    tell whether a check ran on the workspace as it is now."""
    digest = hashlib.sha256()
    for current, directories, names in os.walk(workspace.root, followlinks=False):
        directories[:] = sorted(d for d in directories if d not in SKIPPED_DIRECTORIES)
        for name in sorted(names):
            path = Path(current) / name
            relative = path.relative_to(workspace.root).as_posix()
            # The name's bytes: the same as UTF-8 for every valid name, and defined for one
            # that is not (an undecodable name never makes the digest raise).
            digest.update(os.fsencode(relative) + b"\x00")
            if path.is_symlink():
                digest.update(b"link:" + os.fsencode(os.readlink(path)))
            elif path.is_file():
                digest.update(hashlib.sha256(path.read_bytes()).digest())
            digest.update(b"\x00")
    return "sha256:" + digest.hexdigest()


def workspace_view(workspace: Workspace) -> WorkspaceView:
    """The workspace as it is now, for the strategy and the command memory: the content digest
    of every file outside the metadata directories (``sha256:<hex>``, as ``read_file`` reports
    it), and a fingerprint of the whole: those digests, plus each file's size and modification
    time inside the metadata directories (``.git`` and the like, too large to hash every time),
    so a command whose result depends on them is not answered from memory after they change."""
    files: dict[str, str] = {}
    digest = hashlib.sha256()
    for current, directories, names in os.walk(workspace.root, followlinks=False):
        directories.sort()
        inner = Path(current).relative_to(workspace.root).parts
        skipped = any(part in SKIPPED_DIRECTORIES for part in inner)
        for name in sorted(names):
            path = Path(current) / name
            relative = path.relative_to(workspace.root).as_posix()
            digest.update(os.fsencode(relative) + b"\x00")
            try:
                if path.is_symlink():
                    digest.update(b"link:" + os.fsencode(os.readlink(path)))
                elif skipped:
                    found = path.lstat()
                    digest.update(f"stat:{found.st_size}:{found.st_mtime_ns}".encode())
                elif path.is_file():
                    content = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
                    files[relative] = content
                    digest.update(content.encode())
            except OSError:
                digest.update(b"unreadable")
            digest.update(b"\x00")
    return WorkspaceView("sha256:" + digest.hexdigest(), files)


def workspace_fingerprint(workspace: Workspace) -> str:
    """The fingerprint of :func:`workspace_view`."""
    return workspace_view(workspace).fingerprint


def check_line(check: Sequence[str]) -> str:
    """The check as people read it."""
    return shlex.join(check)


def finish_check_pack(
    workspace: Workspace,
    runner: CommandRunner,
    check: Sequence[str],
    observations: ObservationSink,
    *,
    wall_seconds: int = DEFAULT_WALL_SECONDS,
    remaining: Callable[[], float | None] = lambda: None,
    memory: CommandMemory | None = None,
) -> Pack:
    """The host's own ``finish_check`` action: the runner runs exactly the configured command
    (no arguments, so nothing can be appended to it) and keeps no file change. Only the host
    proposes it; the decider is told it is not available. The wait for the runner is bounded
    and its report checked as for ``run_command``. The check always runs; with ``memory`` its
    result is remembered, so the agent running the same command line on the same workspace is
    answered from it (:class:`~slimx_agent.capabilities.command.CommandMemory`)."""
    argv = tuple(check)
    descriptor = ActionDescriptor(
        name=FINISH_CHECK,
        label="Finish check" + ("" if runs_isolated(runner) else " (no isolation)"),
        family="reference",
        capability=WRITE,
        level=EffectLevel.L1,
        idempotency=Idempotency.MANUAL,
        grant=COMMAND_GRANT,
        arguments_schema={"type": "object", "properties": {}, "additionalProperties": False},
        description="The host's verification of a finish: it runs the configured check command "
        "exactly, on the workspace as it is.",
        returns="the check's exit code and output",
        limits="proposed only by the host",
    )

    def handle(context: Any, run: Any, step: Any, profile: Any, /) -> dict[str, Any] | None:
        request = CommandRequest(argv=argv, shown=check_line(argv), wall_seconds=wall_seconds)

        def keeps_nothing(paths: Sequence[str]) -> str:
            return "the finish check keeps no change"

        return run_observed(
            runner,
            workspace,
            request,
            keeps_nothing,
            observations,
            step,
            remaining=remaining,
            memory=memory,
            reuse=False,
        )

    return Pack((descriptor,), {FINISH_CHECK: handle})


class RunnerFaultSeen(RuntimeError):
    """The host's runner broke its contract on a step: the reference host pauses the run."""


class StoreSink:
    """A :class:`~slimx_agent.objective.ProposalSink` that persists proposals as new pending
    steps in a reference store, in order."""

    def __init__(self, store: InMemoryRunStore) -> None:
        self._store = store

    def propose(
        self, run: RunRecord, decision_id: str, proposals: Sequence[Proposal], /
    ) -> list[StepRecord]:
        return [
            self._store.add_step(
                run.id,
                proposal.type,
                proposal.arguments,
                title=proposal.title,
                decision_id=decision_id,
            )
            for proposal in proposals
        ]


class ReferenceHost(BaseObjectiveHost[RunRecord, StepRecord]):
    """The objective host of a standalone run. ``check`` is the finish check's argv, or
    ``None``."""

    def __init__(
        self,
        store: InMemoryRunStore,
        mandate: Mandate,
        observations: ObservationReader,
        *,
        workspace: Workspace,
        check: Sequence[str] | None = None,
        check_seconds: int = DEFAULT_WALL_SECONDS,
        guidance: GuidanceInbox | None = None,
        usage: UsageMeter | None = None,
        interrupted: Callable[[], bool] = lambda: False,
    ) -> None:
        self._interrupted = interrupted
        self._store = store
        self._mandate = mandate
        self._observations = observations
        self._workspace = workspace
        self._check = tuple(check) if check else None
        self._check_seconds = check_seconds
        self._guidance = guidance or GuidanceInbox()
        self._meter = usage
        self.summary = ""
        self.verified = False

    def mandate(self, run: RunRecord, /) -> Mandate:
        return self._mandate

    def observe(self, run: RunRecord, step: StepRecord, observation: Observation, /) -> None:
        """A step that failed because the host's runner broke its contract (a change the mandate
        refuses, kept or made in the workspace, or changes kept without ``apply``) pauses the run
        (``host_error``): the workspace may hold changes nobody admitted, and a member should
        look before it goes on."""
        if observation.status == "failed" and (step.error or "").startswith(RUNNER_FAULT):
            raise RunnerFaultSeen(step.error)

    def check_lease(self) -> None:
        """Once the person interrupted a command, the drive stops as soon as that command's step
        is settled on the journal (state and event): :class:`~slimx_agent.objective.LeaseLost`,
        which ends the drive without writing anything more."""
        if self._interrupted() and self._all_settled():
            raise LeaseLost("interrupted by the person (SIGINT)")

    def _all_settled(self) -> bool:
        for run in self._store.runs():
            recorded = {
                str(event.get("agent_step_id"))
                for event in self._store.events(run.id)
                if event["type"] in (contracts.STEP_COMPLETED, contracts.STEP_FAILED)
            }
            for step in self._store.get_steps(run.id):
                if step.status == "running":
                    return False
                if step.status in ("completed", "failed") and str(step.id) not in recorded:
                    return False
        return True

    def available_actions(self, run: RunRecord, /) -> Mapping[str, str | None]:
        """The host's own finish check is never the decider's to propose, and ``run_command`` is
        withheld while the mandate allows no command without asking (every use would stop the
        run for a member)."""
        withheld: dict[str, str | None] = {FINISH_CHECK: "only the host runs the finish check"}
        if not self._mandate.scope.allowed_commands:
            withheld["run_command"] = "no command is allowed without asking in this run"
        return withheld

    def usage(self, run: RunRecord, /) -> Usage | None:
        """The run's cumulative model usage as metered (zero before the first call; unknown when
        replies did not report it)."""
        meter = self._meter
        if meter is None:
            return None
        fresh = meter.calls == 0
        return Usage(
            tokens=meter.tokens if meter.tokens is not None else (0 if fresh else None),
            cost=meter.cost if meter.cost is not None else (0.0 if fresh else None),
        )

    def pending_guidance(self, run: RunRecord, /) -> Sequence[Guidance]:
        return self._guidance.pending()

    def guidance_applied(
        self, run: RunRecord, guidance_ids: Sequence[str], decision_id: str, /
    ) -> None:
        self._guidance.applied(guidance_ids)

    def observation_text(self, run: RunRecord, step: StepRecord, /) -> str | None:
        refs: Mapping[str, Any] = step.output_refs or {}
        ref = refs.get(OBSERVATION_REF)
        if not isinstance(ref, str):
            return None
        try:
            return self._observations.read(ref, 0, MAX_OBSERVATION_TEXT)
        except KeyError:
            return None

    def retry(self, run: RunRecord, step: StepRecord, /) -> StepRecord:
        """A replay-safe action whose outcome was lost (a process stopped mid-action) runs again
        as a new attempt."""
        return self._store.set_step_state(step.id, "pending")

    def verify_finish(self, run: RunRecord, decision: Decision[StepRecord], /) -> FinishVerdict:
        self.summary = decision.reason
        if self._check is None:
            self.verified = False
            return FinishVerdict(True, "accepted without a check: no finish check is configured")
        digest = workspace_digest(self._workspace)
        checks = [
            step
            for step in self._store.get_steps(run.id)
            if step.origin == ORIGIN_CHECK and step.status in _SETTLED
        ]
        last = checks[-1] if checks else None
        if last is None or last.meta.get("workspace") != digest:
            self._store.add_step(
                run.id,
                FINISH_CHECK,
                {},
                title="Finish check",
                origin=ORIGIN_CHECK,
                decision_id=decision.decision_id,
                meta={"workspace": digest},
            )
            return FinishVerdict(
                False, "verification queued: the finish check runs first", deferred=True
            )
        exit_code = (last.output_refs or {}).get("exit_code")
        if last.status == "completed" and exit_code == 0:
            self.verified = True
            return FinishVerdict(True, f"the finish check passed: {check_line(self._check)}")
        return FinishVerdict(
            False,
            f"the finish check failed on this workspace ({check_line(self._check)}: "
            f"{last.status}, exit code {exit_code}); fix it before finishing",
        )
