"""The reference objective host: the seams a standalone run needs, over the reference stores.

:class:`ReferenceHost` supplies the mandate, guidance from a :class:`GuidanceInbox`, the
transcript (each settled action's stored observation text) and the **finish check**. With a
check command configured, a finish is verified by running that command on the workspace as it
is: the host queues the check as an ordinary ``run_command`` action (so the mandate judges it and
the decider sees its output) and defers the verdict; the next finish on an unchanged workspace
is accepted when the check passed and rejected when it failed. Without a check, a finish is
accepted on the decider's word, and the outcome says so.

:class:`StoreSink` is the proposal sink: proposals become new pending steps, in order.
"""

from __future__ import annotations

import hashlib
import os
import shlex
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from slimx_agent.capabilities.command import DEFAULT_WALL_SECONDS
from slimx_agent.capabilities.workspace import SKIPPED_DIRECTORIES, Workspace
from slimx_agent.mandate import Mandate
from slimx_agent.native.ports import OBSERVATION_REF, ObservationReader
from slimx_agent.objective import (
    MAX_OBSERVATION_TEXT,
    BaseObjectiveHost,
    Decision,
    FinishVerdict,
    Guidance,
    Proposal,
    Usage,
)
from slimx_agent.reference.state import GuidanceInbox, UsageMeter
from slimx_agent.reference.store import InMemoryRunStore, RunRecord, StepRecord

ORIGIN_CHECK: Final = "check"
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
            digest.update(relative.encode("utf-8") + b"\x00")
            if path.is_symlink():
                digest.update(b"link:" + os.readlink(path).encode("utf-8"))
            elif path.is_file():
                digest.update(hashlib.sha256(path.read_bytes()).digest())
            digest.update(b"\x00")
    return "sha256:" + digest.hexdigest()


def check_arguments(
    check: Sequence[str], wall_seconds: int = DEFAULT_WALL_SECONDS
) -> dict[str, Any]:
    """The ``run_command`` arguments of the finish check (it never keeps file changes)."""
    return {"argv": list(check), "wall_seconds": wall_seconds}


def check_line(check: Sequence[str]) -> str:
    """The check as the mandate sees it (an allowed-command entry)."""
    return shlex.join(check)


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
    ) -> None:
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
                "run_command",
                check_arguments(self._check, self._check_seconds),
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
