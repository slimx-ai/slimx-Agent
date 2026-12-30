"""Run stores for the reference host: in memory, and a JSON-lines journal on disk.

Both implement the engine's :class:`~slimx_agent.store.RunStore`. The journal store appends one
JSON line per change and replays the file when it opens, so a fresh process continues the run.

**What the journal stores:** the run record (status, approval policy, grants), every step (type,
title, arguments, status, error, output references, who created it) and every engine event
(types, sequence numbers and the engine's small payloads: references, digests, reason codes and
decision rationales). Step arguments are what the decider proposed, so a ``write_file`` step
holds the content it writes. The journal never holds model prompts, model replies or
observation text; see :mod:`slimx_agent.reference.state` for what else the reference host keeps.
"""

from __future__ import annotations

import heapq
import json
import os
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from slimx_agent import contracts
from slimx_agent.store import UNSET, EventPayload, HostId, OutputRefs, PlanWindow, UnsetType


@dataclass
class RunRecord:
    """One objective run, as the engine reads it."""

    id: str
    status: str = "planned"
    approval_policy: str | None = "auto_complete"
    auto_approve: bool = False
    allowed_tools_json: list[str] | None = field(default_factory=list)
    drive_mode: str = "objective"


@dataclass
class StepRecord:
    """One action in a run. ``origin`` says who created it (``decider`` or the host's
    ``check``); ``meta`` is the host's own bookkeeping, never read by the engine."""

    id: str
    run_id: str
    type: str
    title: str = ""
    status: str = "pending"
    requires_approval: bool = False
    arguments: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    output_refs: dict[str, Any] | None = None
    origin: str = "decider"
    decision_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def requires_v1(self) -> object:
        return self.meta.get("requires_v1")


class InMemoryRunStore:
    """A :class:`~slimx_agent.store.RunStore` in memory, with the helpers a host needs to create
    runs and persist proposed steps."""

    handler_context: Any = None

    def __init__(self) -> None:
        self._runs: dict[str, RunRecord] = {}
        self._steps: dict[str, list[StepRecord]] = {}
        self._by_id: dict[str, StepRecord] = {}
        self._events: dict[str, list[EventPayload]] = {}
        # An action may reopen below the frontier. Keep its immutable position separate
        # from status, since each step object is updated in place, including during replay.
        self._positions: dict[str, int] = {}
        self._states: dict[str, str] = {}
        self._unsettled: dict[str, list[int]] = {}
        self._executed: dict[str, int] = {}
        self._revision: dict[str, int] = {}

    # --- host helpers -------------------------------------------------------------------------

    def create_run(self, run_id: str | None = None, **fields: Any) -> RunRecord:
        run = RunRecord(run_id or uuid.uuid4().hex[:12], **fields)
        if run.id in self._runs:
            raise ValueError(f"run {run.id} already exists")
        self._put_run(run)
        return run

    def update_run(self, run: RunRecord, **fields: Any) -> RunRecord:
        current = self._runs[run.id]
        for name, value in fields.items():
            setattr(current, name, value)
        self._put_run(current)
        return current

    def runs(self) -> list[RunRecord]:
        return list(self._runs.values())

    def add_step(
        self,
        run_id: str,
        type: str,
        arguments: Mapping[str, Any],
        *,
        title: str = "",
        origin: str = "decider",
        decision_id: str = "",
        meta: Mapping[str, Any] | None = None,
    ) -> StepRecord:
        step = StepRecord(
            # Ordinal for people, random suffix so two writers can never mint the same id.
            id=f"s{len(self._by_id) + 1}-{uuid.uuid4().hex[:8]}",
            run_id=run_id,
            type=type,
            title=title or type,
            arguments=dict(arguments),
            origin=origin,
            decision_id=decision_id,
            meta=dict(meta or {}),
        )
        self._put_step(step)
        return step

    def events(self, run_id: HostId) -> list[EventPayload]:
        return list(self._events.get(str(run_id), []))

    # --- the RunStore protocol ------------------------------------------------------------

    def get_run(self, run_id: HostId) -> RunRecord | None:
        return self._runs.get(str(run_id))

    def get_steps(self, run_id: HostId) -> list[StepRecord]:
        return list(self._steps.get(str(run_id), []))

    def read_plan(self, run: RunRecord) -> PlanWindow[StepRecord]:
        key = run.id
        pending = self._unsettled.get(key, [])
        while pending and self._steps[key][pending[0]].status in ("completed", "skipped"):
            heapq.heappop(pending)
        first = self._steps[key][pending[0]] if pending else None
        return PlanWindow(first, self._executed.get(key, 0), str(self._revision.get(key, 0)))

    def complete_plan(self, run: RunRecord, revision: str) -> bool:
        # Single writer under the reference host's run lock. The journal stores both
        # facts in one record so a torn append cannot leave a terminal run without its event.
        if self._runs[run.id].status != "running" or revision != str(self._revision.get(run.id, 0)):
            return False
        if self.read_plan(run).step is not None:
            return False
        event: EventPayload = {
            "sequence": self.next_sequence(run.id),
            "type": contracts.RUN_COMPLETED,
            "run_id": run.id,
            "agent_step_id": None,
            "payload_json": {},
        }
        self._put_completion(event)
        return True

    def _put_completion(self, event: EventPayload) -> None:
        key = str(event["run_id"])
        self._runs[key].status = "completed"
        self._events[key].append(event)

    def get_step(self, step_id: HostId) -> StepRecord | None:
        return self._by_id.get(str(step_id))

    def set_run_status(self, run: RunRecord, status: str) -> RunRecord:
        return self.update_run(run, status=status)

    def set_step_state(
        self,
        step_id: HostId,
        status: str,
        *,
        error: str | None | UnsetType = UNSET,
        output_refs: OutputRefs | None | UnsetType = UNSET,
    ) -> StepRecord:
        step = self._by_id[str(step_id)]
        step.status = status
        if not isinstance(error, UnsetType):
            step.error = error
        if not isinstance(output_refs, UnsetType):
            step.output_refs = dict(output_refs) if output_refs is not None else None
        self._put_step(step)
        return step

    def rollback(self) -> None:
        """Every write is already durable; there is nothing uncommitted to discard."""

    def append_event(
        self,
        run_id: HostId,
        type: str,
        *,
        step_id: HostId | None = None,
        payload: dict[str, Any] | None = None,
        commit: bool = True,
    ) -> EventPayload:
        key = str(run_id)
        event: EventPayload = {
            "sequence": self.next_sequence(key),
            "type": type,
            "run_id": key,
            "agent_step_id": None if step_id is None else str(step_id),
            "payload_json": json.loads(json.dumps(payload or {}, default=str)),
        }
        self._put_event(event)
        return event

    def next_sequence(self, run_id: HostId) -> int:
        return len(self._events.get(str(run_id), [])) + 1

    def drained_events(self, run_id: HostId, after_sequence: int) -> list[EventPayload]:
        return self._events.get(str(run_id), [])[max(0, after_sequence) :]

    # --- storage (the journal store also writes each change to disk) -------------------------

    def _put_run(self, run: RunRecord) -> None:
        self._runs[run.id] = run
        self._steps.setdefault(run.id, [])
        self._events.setdefault(run.id, [])

    def _put_step(self, step: StepRecord) -> None:
        key = step.run_id
        if step.id not in self._by_id:
            rows = self._steps.setdefault(key, [])
            self._positions[step.id] = len(rows)
            rows.append(step)
        old = self._states.get(step.id)
        if (old is None or old in ("completed", "skipped")) and step.status not in (
            "completed",
            "skipped",
        ):
            heapq.heappush(self._unsettled.setdefault(key, []), self._positions[step.id])
        counted = ("completed", "failed")
        self._executed[key] = (
            self._executed.get(key, 0) + int(step.status in counted) - int(old in counted)
        )
        self._revision[key] = self._revision.get(key, 0) + 1
        self._states[step.id] = step.status
        self._by_id[step.id] = step

    def _put_event(self, event: EventPayload) -> None:
        self._events.setdefault(str(event["run_id"]), []).append(event)


class JsonlRunStore(InMemoryRunStore):
    """An :class:`InMemoryRunStore` that appends every change to a JSON-lines journal (created
    0600) and replays it on open.

    Exactly one torn record is tolerated: a final line without its newline (a write cut short by
    a crash). If it does not parse it is cut away before anything else is appended, so the next
    record never joins it; if it does, its newline is restored. Any complete line that does not
    parse refuses the journal. One writer at a time: the reference host holds the state
    directory's lock for the life of a run."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        super().__init__()
        self.path = Path(path)
        if self.path.exists():
            self._replay()

    def _replay(self) -> None:
        """Rebuild the records through the in-memory writers, so nothing is appended again."""
        data = self.path.read_bytes()
        complete, newline, torn = data.rpartition(b"\n")
        for number, line in enumerate(complete.decode("utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                self._apply(line)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{self.path}: line {number} is not a journal entry") from exc
        if not torn:
            return
        try:
            self._apply(torn.decode("utf-8"))
        except (ValueError, KeyError, TypeError):
            # Cut the torn record away, so the next append starts on a line of its own.
            with self.path.open("r+b") as handle:
                handle.truncate(len(complete) + len(newline))
        else:
            with self.path.open("ab") as handle:
                handle.write(b"\n")

    def _apply(self, line: str) -> None:
        entry = json.loads(line)
        kind, record = entry["kind"], entry["record"]
        if kind == "run":
            super()._put_run(RunRecord(**record))
        elif kind == "step":
            existing = self._by_id.get(record["id"])
            if existing is None:
                super()._put_step(StepRecord(**record))
            else:
                existing.__dict__.update(record)
                super()._put_step(existing)
        elif kind == "plan_completed":
            super()._put_completion(record)
        elif kind == "event":
            super()._put_event(record)
        else:
            raise ValueError(f"unknown entry kind {kind!r}")

    def _put_completion(self, event: EventPayload) -> None:
        self._append("plan_completed", event)
        super()._put_completion(event)

    def _append(self, kind: str, record: Mapping[str, Any]) -> None:
        line = json.dumps({"kind": kind, "record": record}, sort_keys=True, default=str)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(descriptor, "ab") as handle:
            handle.write((line + "\n").encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())

    def _put_run(self, run: RunRecord) -> None:
        super()._put_run(run)
        self._append("run", asdict(run))

    def _put_step(self, step: StepRecord) -> None:
        super()._put_step(step)
        self._append("step", asdict(step))

    def _put_event(self, event: EventPayload) -> None:
        self._append("event", event)
        super()._put_event(event)
