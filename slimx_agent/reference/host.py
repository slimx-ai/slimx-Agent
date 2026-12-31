"""The reference objective host: the seams a standalone run needs, over the reference stores.

:class:`ReferenceHost` supplies the mandate, guidance from a :class:`GuidanceInbox`, the
transcript (each settled action's stored observation text) and the **finish check**. With a
check command configured, a finish is verified by running exactly that command on the
workspace as it is: the host queues its own ``finish_check`` action (so the mandate judges it and
the decider sees its output; the check is not an allowed command prefix, so nothing can be
appended to it) and defers the verdict, which is then that check's result. A check that passed
on the workspace as it is verifies a later finish without running again; after a check that did
not pass, a later finish runs it again (what it checks may lie outside the workspace), at most
:data:`MAX_CHECK_RUNS` times in a row on the same content, after which a finish on that content
is rejected on the last result without running it. Without a check, a finish is accepted on the
decider's word, and the outcome says so.

:class:`StoreSink` is the proposal sink: proposals become new pending steps, in order.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import stat
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from slimx_agent import contracts, dependencies
from slimx_agent.actions import WRITE, ActionDescriptor, EffectLevel, Idempotency
from slimx_agent.capabilities.base import ObservationSink, Pack
from slimx_agent.capabilities.command import (
    DEFAULT_WALL_SECONDS,
    RUNNER_FAULT,
    CommandRepeats,
    CommandRequest,
    CommandRunner,
    run_observed,
    runs_isolated,
)
from slimx_agent.capabilities.workspace import SKIPPED_DIRECTORIES, Workspace, WorkspaceError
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
from slimx_agent.tools import StepExecutionError
from slimx_agent.verification import (
    VerificationClaim,
    VerificationEvidence,
    VerificationFact,
    evaluate,
)

ORIGIN_CHECK: Final = "check"
FINISH_CHECK: Final = "finish_check"
# The most times in a row a failing finish check runs on the same workspace content (later
# finishes on that content are rejected on its last result without running it).
MAX_CHECK_RUNS: Final = 3
# The grant every command-running action needs (the contract's run_command grant).
COMMAND_GRANT: Final = "code_write"
_SETTLED: Final = frozenset({"completed", "failed", "skipped"})


# The most a bounded fingerprint covers (repeat recognition's and the strategy's view): entries
# walked (files, directories and links, metadata directories included) and file content read.
# Past either, no bounded fingerprint is taken (:class:`WorkspaceTooLarge`).
FINGERPRINT_MAX_ENTRIES: Final = 20_000
FINGERPRINT_MAX_BYTES: Final = 128 * 1024 * 1024


class WorkspaceTooLarge(RuntimeError):
    """The workspace holds more than a bounded fingerprint covers."""


def workspace_view(
    workspace: Workspace,
    *,
    max_entries: int | None = FINGERPRINT_MAX_ENTRIES,
    max_bytes: int | None = FINGERPRINT_MAX_BYTES,
) -> WorkspaceView:
    """The workspace as it is now: ``files``, the content digest of every regular file outside
    the metadata directories (``sha256:<hex>``, as ``read_file`` reports it), and
    ``fingerprint``, a digest of what can change a command's result inside the workspace.

    The fingerprint covers every entry's path and type (directories, empty ones included,
    regular files, links and anything else), every entry's permission bits (``mode & 0o7777``)
    and modification time (nanoseconds, the link's own for a link: a ``touch`` that changes no
    byte still moves it, as it can change what ``make`` does), each regular file's content, and
    each link's target, read and never followed (a link to a directory is a link, never
    walked). Inside the metadata directories (``.git``, ``node_modules`` and the like) each
    file's size and modification time stand for its content. An entry that cannot be read
    counts as unreadable. Past ``max_entries`` entries or ``max_bytes`` bytes of content it
    raises :class:`WorkspaceTooLarge` instead of answering for part of the workspace (``None``:
    no bound)."""
    files: dict[str, str] = {}
    digest = hashlib.sha256()
    root = workspace.root
    entries = hashed = 0

    def unreadable(error: OSError) -> None:
        digest.update(b"unreadable-directory:" + os.fsencode(error.filename or "") + b"\x00")

    def mode(found: os.stat_result) -> bytes:
        kind, bits = stat.S_IFMT(found.st_mode), stat.S_IMODE(found.st_mode)
        return f"{kind:o}:{bits:o}:{found.st_mtime_ns}:".encode()

    try:
        digest.update(b"root:" + mode(os.lstat(root)) + b"\x00")
    except OSError:
        digest.update(b"root:unreadable\x00")
    for current, directories, names in os.walk(root, onerror=unreadable, followlinks=False):
        here = Path(current)
        skipped = any(part in SKIPPED_DIRECTORIES for part in here.relative_to(root).parts)
        # A link to a directory is an entry of its own (its target), never walked into.
        links = {name for name in directories if (here / name).is_symlink()}
        directories[:] = sorted(name for name in directories if name not in links)
        for name in sorted([*names, *links, *directories]):
            entries += 1
            if max_entries is not None and entries > max_entries:
                raise WorkspaceTooLarge(f"more than {max_entries} entries")
            path = here / name
            relative = path.relative_to(root).as_posix()
            # The name's bytes: the same as UTF-8 for every valid name, and defined for one
            # that is not (an undecodable name never makes the digest raise).
            digest.update(os.fsencode(relative) + b"\x00")
            try:
                found = path.lstat()
                digest.update(mode(found))
                if stat.S_ISLNK(found.st_mode):
                    digest.update(b"link:" + os.fsencode(os.readlink(path)))
                elif stat.S_ISREG(found.st_mode) and skipped:
                    digest.update(f"stat:{found.st_size}:{found.st_mtime_ns}".encode())
                elif stat.S_ISREG(found.st_mode):
                    hashed += found.st_size
                    if max_bytes is not None and hashed > max_bytes:
                        raise WorkspaceTooLarge(f"more than {max_bytes} bytes of content")
                    content = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
                    files[relative] = content
                    digest.update(content.encode())
            except OSError:
                digest.update(b"unreadable")
            digest.update(b"\x00")
    return WorkspaceView("sha256:" + digest.hexdigest(), files)


def workspace_fingerprint(workspace: Workspace) -> str:
    """The bounded fingerprint of :func:`workspace_view` (it raises
    :class:`WorkspaceTooLarge` past the bound)."""
    return workspace_view(workspace).fingerprint


def workspace_digest(workspace: Workspace) -> str:
    """The same fingerprint without a bound, for the finish check: the host can tell whether a
    check ran on the workspace as it is now (content, modes, links and directories alike)."""
    return workspace_view(workspace, max_entries=None, max_bytes=None).fingerprint


def check_line(check: Sequence[str]) -> str:
    """The check as people read it."""
    return shlex.join(check)


def finish_check_pack(
    workspace: Workspace,
    runner: CommandRunner,
    check: Sequence[str],
    observations: ObservationSink,
    *,
    claim_for: Callable[[], VerificationClaim] | None = None,
    wall_seconds: int = DEFAULT_WALL_SECONDS,
    remaining: Callable[[], float | None] = lambda: None,
    repeats: CommandRepeats | None = None,
    mandate_for: Callable[[Any], Mandate] | None = None,
) -> Pack:
    """The host's own ``finish_check`` action: the runner runs exactly the configured command
    (no arguments, so nothing can be appended to it) and keeps no file change. Only the host
    proposes it; the decider is told it is not available. The wait for the runner is bounded
    and its report checked as for ``run_command``. When the host queues it, it runs; with
    ``repeats`` its run is recorded under the run's mandate (``mandate_for``), so a run of the same command
    line on the same workspace under the same mandate is recognised as a repeat of it
    (:class:`~slimx_agent.capabilities.command.CommandRepeats`)."""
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
        if claim_for is not None and step.meta.get("claim_digest") != claim_for().digest:
            raise StepExecutionError("the queued check no longer matches this claim")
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
            repeats=repeats,
            scope=mandate_for(run).digest() if mandate_for is not None else "",
        )

    return Pack((descriptor,), {FINISH_CHECK: handle})


class RunnerFaultSeen(RuntimeError):
    """The host's runner broke its contract on a step: the reference host pauses the run."""


class StoreSink:
    """A :class:`~slimx_agent.objective.ProposalSink` that persists proposals as new pending
    steps in a reference store, in order."""

    supports_dependencies_v1 = True

    def __init__(self, store: InMemoryRunStore) -> None:
        self._store = store

    def propose(
        self, run: RunRecord, decision_id: str, proposals: Sequence[Proposal], /
    ) -> list[StepRecord]:
        positions = [item.requires for item in proposals]
        dependencies.validate_positions(positions)
        bound = any(positions)
        steps: list[StepRecord] = []
        for proposal in proposals:
            required = [steps[index - 1].id for index in proposal.requires]
            steps.append(
                self._store.add_step(
                    run.id,
                    proposal.type,
                    proposal.arguments,
                    title=proposal.title,
                    decision_id=decision_id,
                    meta={"requires_v1": required} if bound else None,
                )
            )
        return steps


@dataclass(frozen=True)
class CheckEvaluation:
    """One view for finish, reporting and recovery. Raw results remain in the journal."""

    claim: VerificationClaim
    evidence: VerificationEvidence
    last: StepRecord | None
    consecutive: int
    count: int

    def summary(self) -> str:
        if self.last is None or self.evidence.status == "unverified":
            return f"finish check unverified ({self.evidence.reason})"
        result = (
            "passed" if self.evidence.status == "passed" else f"failed ({self.evidence.reason})"
        )
        return f"finish check `{self.last.meta['command']}` {result}, last of {self.count} runs"

    def to_json(self) -> dict[str, Any]:
        return {"claim": self.claim.to_json(), "evidence": self.evidence.to_json()}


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
        objective: str = "",
        check_revision: str | None = None,
        check_inputs: Mapping[str, str] | None = None,
        runner_ref: str | None = None,
        guidance: GuidanceInbox | None = None,
        usage: UsageMeter | None = None,
        decision_budget_limit: Callable[[], tuple[str, str] | None] | None = None,
        interrupted: Callable[[], bool] = lambda: False,
    ) -> None:
        self._interrupted = interrupted
        self._store = store
        self._mandate = mandate
        self._observations = observations
        self._workspace = workspace
        self._check = tuple(check) if check else None
        self._check_seconds = check_seconds
        self._objective = objective or mandate.brief_digest
        self._inputs = tuple((check_inputs or {}).items())
        self._checker_id = json.dumps([self._check, runner_ref, check_revision])
        self._checks: dict[str, list[StepRecord]] = {}
        self._guidance = guidance or GuidanceInbox()
        self._meter = usage
        self.decision_budget_limit = decision_budget_limit
        self.summary = ""
        self.verified = False

    def mandate(self, run: RunRecord, /) -> Mandate:
        return self._mandate

    def world_fingerprint(self, run: RunRecord, /) -> str | None:
        """Fresh bounded evidence for the engine's repeat check, independent of its progress
        signature. Past the bound, only the existing outcome-based stall rule applies."""
        try:
            return workspace_fingerprint(self._workspace)
        except WorkspaceTooLarge:
            return None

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

    def prerequisite_version(self, run: RunRecord, producer: StepRecord, /) -> str | None:
        """Only certify an input whose current bytes match the completed operation."""
        if producer.type not in ("write_file", "read_file"):
            return None
        refs = producer.output_refs or {}
        path = producer.arguments.get("path")
        size = refs.get("bytes")
        if not isinstance(path, str) or type(size) is not int or size < 0:
            return None
        expected = refs.get("sha256")
        if producer.type == "read_file" and (
            not expected or refs.get("coverage", "complete") != "complete"
        ):
            return None
        try:
            data, actual = self._workspace.read(path, size)
        except (WorkspaceError, OSError):
            return None
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        if producer.type == "write_file":
            expected = (
                "sha256:" + hashlib.sha256(producer.arguments["content"].encode()).hexdigest()
            )
        return digest if actual == size and digest == expected else None

    def claim(self, subject: str | None = None) -> VerificationClaim:
        return VerificationClaim(
            "objective",
            "finish",
            self._objective,
            self._mandate.brief_digest,
            self._checker_id,
            subject or workspace_digest(self._workspace),
            self._inputs,
        )

    def _check_rows(self, run: RunRecord) -> list[StepRecord]:
        # The reference store updates rows in place. Rebuild once after opening a
        # journal, then track the checks we queue without rescanning all actions.
        if run.id not in self._checks:
            self._checks[run.id] = [
                step
                for step in self._store.get_steps(run.id)
                if step.origin == ORIGIN_CHECK and step.type == FINISH_CHECK
            ]
        return self._checks[run.id]

    def progress(self, run: RunRecord, view: WorkspaceView | None) -> tuple[VerificationFact, ...]:
        if not self._check_rows(run):
            return ()
        result = self.evaluation(run, view.fingerprint if view else "unknown")
        refs = (result.last.output_refs or {}) if result.last else {}
        return (VerificationFact(result.claim, result.evidence, refs.get(OBSERVATION_REF)),)

    def evaluation(self, run: RunRecord, subject: str | None = None) -> CheckEvaluation:
        claim = self.claim(subject)
        current = claim.digest
        last: StepRecord | None = None
        completed = 0
        consecutive = 0
        for step in self._check_rows(run):
            if step.status not in _SETTLED:
                continue
            if (
                step.meta.get("claim_digest") != current
                or step.meta.get("claim") != claim.to_json()
                or step.meta.get("command") != check_line(self._check or ())
            ):
                consecutive = 0
                continue
            last = step
            if step.status == "completed":
                completed += 1
                consecutive += 1
        raw = None
        if last is not None and last.status == "completed":
            code = (last.output_refs or {}).get("exit_code")
            if type(code) is int:
                raw = VerificationEvidence(
                    current, "passed" if code == 0 else "failed", last.id, f"exit code {code}"
                )
        return CheckEvaluation(claim, evaluate(claim, raw), last, consecutive, completed)

    def verify_finish(self, run: RunRecord, decision: Decision[StepRecord], /) -> FinishVerdict:
        self.summary = decision.reason
        self.verified = False
        if self._check is None:
            return FinishVerdict(True, "accepted without a check: no finish check is configured")
        result = self.evaluation(run)
        last = result.last
        if result.evidence.status == "passed":
            self.verified = True
            return FinishVerdict(True, f"the finish check passed: {check_line(self._check)}")
        own = last is not None and last.decision_id == decision.decision_id
        if last is not None and own and result.evidence.status == "unverified":
            return FinishVerdict(
                False,
                f"the finish check did not return a result ({last.status}); resolve the refusal before finishing",
            )
        # A refusal does not consume an invocation. Retry a failed check on a new finish
        # only within the existing per-content allowance.
        spent = result.consecutive >= MAX_CHECK_RUNS
        if not own and not spent:
            queued = self._store.add_step(
                run.id,
                FINISH_CHECK,
                {},
                title="Finish check",
                origin=ORIGIN_CHECK,
                decision_id=decision.decision_id,
                meta={
                    "workspace": result.claim.subject_id,
                    "command": check_line(self._check),
                    "claim_digest": result.claim.digest,
                    "claim": result.claim.to_json(),
                },
            )
            self._check_rows(run).append(queued)
            return FinishVerdict(
                False, "verification queued: the finish check runs first", deferred=True
            )
        assert last is not None
        again = (
            f"; it has failed {result.consecutive} times in a row on this content and runs again only "
            "after the workspace changes"
            if spent and not own
            else ""
        )
        return FinishVerdict(
            False,
            f"the finish check failed on this workspace ({check_line(self._check)}: "
            f"{last.status}, {result.evidence.reason}){again}; fix it before finishing",
        )
