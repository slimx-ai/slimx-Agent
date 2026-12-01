"""Representative plan-mode drives, recorded as the exact sequence of store calls they make.

``tests/test_plan_equivalence.py`` replays every scenario against this checkout's engine and
compares it with ``tests/golden/plan_mode_0_21_0.json``, which was recorded by running this same
module against the pinned 0.21.0 source (commit 841e51df)::

    git archive 841e51df slimx_agent | tar -x -C /tmp/agent-0.21.0
    PYTHONPATH=/tmp/agent-0.21.0 python tests/_plan_scenarios.py > tests/golden/plan_mode_0_21_0.json

The module therefore uses only API that both versions share. A trace lists every store call
(method and arguments), every yielded event sequence, run-end hook calls, and how the drive
ended, so plan mode is proven to behave identically, not just to end in the same state.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from typing import Any

from slimx_agent import engine
from slimx_agent.store import UNSET
from slimx_agent.tools import (
    StepActionPrepared,
    StepExecutionError,
    StepNotApplicable,
    StepOutcomeUnknown,
    ToolRegistry,
)


@dataclass
class Run:
    id: str
    status: str = "planned"
    approval_policy: str | None = "auto_complete"
    auto_approve: bool = False
    allowed_tools_json: list[str] | None = None
    budget_max_steps: int | None = None
    budget_max_wall_seconds: int | None = None
    preapproved_tools: list[str] | None = None


@dataclass
class Step:
    id: str
    type: str
    title: str = "step"
    status: str = "pending"
    requires_approval: bool = False
    error: str | None = None
    output_refs: dict[str, Any] | None = None


def _plain(value: Any) -> Any:
    if value is UNSET:
        return "<UNSET>"
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value


@dataclass
class RecordingStore:
    run: Run
    steps: list[Step]
    calls: list[list[Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)

    def _log(self, *entry: Any) -> None:
        self.calls.append([_plain(part) for part in entry])

    @property
    def handler_context(self) -> str:
        self._log("handler_context")
        return "ctx"

    def get_run(self, run_id: str) -> Run | None:
        self._log("get_run", run_id)
        return self.run if run_id == self.run.id else None

    def get_steps(self, run_id: str) -> list[Step]:
        self._log("get_steps", run_id)
        return list(self.steps)

    def get_step(self, step_id: str) -> Step | None:
        self._log("get_step", step_id)
        return next((s for s in self.steps if s.id == step_id), None)

    def set_run_status(self, run: Run, status: str) -> Run:
        self._log("set_run_status", run.id, status)
        self.run.status = status
        return self.run

    def set_step_state(self, step_id: str, status: str, *, error=UNSET, output_refs=UNSET):
        self._log("set_step_state", step_id, status, error, output_refs)
        step = next(s for s in self.steps if s.id == step_id)
        step.status = status
        if error is not UNSET:
            step.error = error
        if output_refs is not UNSET:
            step.output_refs = output_refs
        return step

    def rollback(self) -> None:
        self._log("rollback")

    def append_event(self, run_id, type, *, step_id=None, payload=None, commit=True):
        self._log("append_event", run_id, type, step_id, payload, commit)
        event = {
            "sequence": len(self.events) + 1,
            "type": type,
            "agent_step_id": step_id,
            "payload_json": payload,
        }
        self.events.append(event)
        return event

    def next_sequence(self, run_id: str) -> int:
        self._log("next_sequence", run_id)
        return len(self.events) + 1

    def drained_events(self, run_id: str, after_sequence: int) -> list[dict[str, Any]]:
        self._log("drained_events", run_id, after_sequence)
        return [e for e in self.events if e["sequence"] > after_sequence]


def _ok(ctx: Any, run: Run, step: Step, profile: Any) -> dict[str, Any]:
    return {"ref": step.id}


def _registry(**handlers: Any) -> ToolRegistry[Any, Any, Any, Any]:
    registry: ToolRegistry[Any, Any, Any, Any] = ToolRegistry()
    for step_type in (
        "model_call",
        "web_search",
        "web_fetch",
        "write_file",
        "run_check",
        "mcp_call",
        "create_note",
    ):
        registry.register(step_type, handlers.get(step_type, _ok))
    return registry


def _drive(store: RecordingStore, registry: Any, trace: dict[str, Any]) -> None:
    ends: list[str] = []
    yielded: list[int] = []
    try:
        for _kind, payload in engine.execute_run_events(
            store,
            registry,
            store.run,
            profile="profile",
            on_run_end=lambda run, status: ends.append(status),
        ):
            yielded.append(payload["sequence"])
        ended = "returned"
    except Exception as exc:  # noqa: BLE001 - the trace records how the drive ended
        ended = type(exc).__name__
    trace.setdefault("drives", []).append(
        {
            "ended": ended,
            "yielded": yielded,
            "run_end": ends,
            "run_status": store.run.status,
            "steps": [[s.id, s.status, s.error, _plain(s.output_refs)] for s in store.steps],
        }
    )


def scenarios() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}

    def record(name: str, store: RecordingStore, *drives: Any, registry: Any = None) -> None:
        trace: dict[str, Any] = {}
        reg = registry or _registry()
        for index, before in enumerate(drives):
            if index:
                before(store)
            _drive(store, reg, trace)
        trace["calls"] = store.calls
        out[name] = trace

    def first() -> None:
        return None

    record(
        "happy_path",
        RecordingStore(Run("r"), [Step("s1", "model_call"), Step("s2", "model_call")]),
        first,
    )

    def approve(step_id: str):
        def apply(store: RecordingStore) -> None:
            store.set_step_state(step_id, "approved")
            store.set_run_status(store.run, "planned")

        return apply

    record(
        "manual_parks_review_step_then_runs_after_approval",
        RecordingStore(
            Run("r", approval_policy="manual"),
            [Step("s1", "model_call"), Step("s2", "write_file"), Step("s3", "model_call")],
        ),
        first,
        approve("s2"),
    )
    record(
        "hard_gate_parks_in_auto_complete",
        RecordingStore(
            Run("r", allowed_tools_json=["web_search"]),
            [Step("s1", "web_search"), Step("s2", "model_call")],
        ),
        first,
        approve("s1"),
    )
    record(
        "preapproved_read_runs_in_auto_complete",
        RecordingStore(
            Run("r", allowed_tools_json=["web_search"], preapproved_tools=["web_fetch"]),
            [Step("s1", "web_fetch"), Step("s2", "web_search")],
        ),
        first,
    )
    record(
        "ungranted_tool_skips_before_the_gate",
        RecordingStore(Run("r"), [Step("s1", "web_search"), Step("s2", "model_call")]),
        first,
    )
    record(
        "review_checkpoints_stops_on_a_planner_flag",
        RecordingStore(
            Run("r", approval_policy="review_checkpoints"),
            [Step("s1", "model_call", requires_approval=True), Step("s2", "model_call")],
        ),
        first,
        approve("s1"),
    )
    record(
        "auto_complete_ignores_the_flag_and_clears_an_awaiting_step",
        RecordingStore(
            Run("r"),
            [
                Step("s1", "model_call", requires_approval=True),
                Step("s2", "write_file", status="awaiting_approval"),
            ],
        ),
        first,
    )
    record(
        "legacy_policy_flag_parks_then_auto_approve_clears",
        RecordingStore(
            Run("r", approval_policy=None),
            [Step("s1", "model_call", requires_approval=True), Step("s2", "web_search")],
        ),
        first,
        lambda store: setattr(store.run, "auto_approve", True),
    )

    prepared: dict[str, int] = {"calls": 0}

    def prepare_then_write(ctx: Any, run: Run, step: Step, profile: Any) -> dict[str, Any]:
        prepared["calls"] += 1
        if prepared["calls"] == 1:
            step.status = "pending"
            raise StepActionPrepared("prepared")
        return {"written": True}

    record(
        "prepared_action_reenters_the_gates",
        RecordingStore(Run("r"), [Step("s1", "write_file"), Step("s2", "model_call")]),
        first,
        registry=_registry(write_file=prepare_then_write),
    )

    def prepare_for_review(ctx: Any, run: Run, step: Step, profile: Any) -> dict[str, Any]:
        step.status = "awaiting_approval"
        raise StepActionPrepared("prepared for review")

    record(
        "prepared_action_parks_for_review",
        RecordingStore(Run("r"), [Step("s1", "write_file"), Step("s2", "model_call")]),
        first,
        registry=_registry(write_file=prepare_for_review),
    )

    def unknown(ctx: Any, run: Run, step: Step, profile: Any) -> dict[str, Any]:
        raise StepOutcomeUnknown("lost")

    record(
        "unknown_outcome_ends_the_drive_untouched",
        RecordingStore(Run("r"), [Step("s1", "model_call"), Step("s2", "model_call")]),
        first,
        registry=_registry(model_call=unknown),
    )
    record(
        "step_budget_pauses",
        RecordingStore(
            Run("r", budget_max_steps=1),
            [Step("s1", "model_call"), Step("s2", "model_call"), Step("s3", "web_search")],
        ),
        first,
    )

    def boom(ctx: Any, run: Run, step: Step, profile: Any) -> dict[str, Any]:
        raise StepExecutionError("model exploded")

    record(
        "failure_fails_the_run_once",
        RecordingStore(Run("r"), [Step("s1", "model_call"), Step("s2", "model_call")]),
        first,
        lambda store: setattr(store.run, "status", "running"),
        registry=_registry(model_call=boom),
    )
    record(
        "an_unreported_failed_step_fails_the_run",
        RecordingStore(Run("r"), [Step("s1", "model_call", status="failed")]),
        first,
    )

    def not_applicable(ctx: Any, run: Run, step: Step, profile: Any) -> dict[str, Any]:
        raise StepNotApplicable("nothing to save")

    def crash(ctx: Any, run: Run, step: Step, profile: Any) -> dict[str, Any]:
        raise RuntimeError("bug")

    record(
        "skip_and_crash",
        RecordingStore(
            Run("r", allowed_tools_json=["evidence_write"]),
            [Step("s1", "create_note"), Step("s2", "model_call")],
        ),
        first,
        registry=_registry(create_note=not_applicable, model_call=crash),
    )
    record(
        "running_step_with_its_grant_is_reentered",
        RecordingStore(
            Run("r", allowed_tools_json=["code_write"]), [Step("s1", "run_check", status="running")]
        ),
        first,
    )
    record(
        "running_step_without_its_grant_is_refused",
        RecordingStore(Run("r"), [Step("s1", "run_check", status="running")]),
        first,
    )

    def pause_run(ctx: Any, run: Run, step: Step, profile: Any) -> dict[str, Any]:
        run.status = "paused"
        return {"ok": True}

    record(
        "pause_during_a_step_is_honored",
        RecordingStore(Run("r"), [Step("s1", "model_call"), Step("s2", "web_search")]),
        first,
        registry=_registry(model_call=pause_run),
    )

    def cancel_last(ctx: Any, run: Run, step: Step, profile: Any) -> dict[str, Any]:
        run.status = "cancelled"
        return {"ok": True}

    record(
        "cancel_during_the_last_step_is_honored",
        RecordingStore(Run("r"), [Step("s1", "model_call")]),
        first,
        registry=_registry(model_call=cancel_last),
    )
    record(
        "unknown_type_fails_honestly",
        RecordingStore(Run("r"), [Step("s1", "rm_rf")]),
        first,
    )
    record(
        "connector_call_always_asks",
        RecordingStore(
            Run("r", allowed_tools_json=["mcp_tools"], preapproved_tools=["mcp_call"]),
            [Step("s1", "mcp_call")],
        ),
        first,
    )
    record(
        "terminal_run_does_nothing",
        RecordingStore(Run("r", status="completed"), [Step("s1", "model_call")]),
        first,
    )
    return out


def wall_scenario() -> dict[str, Any]:
    """The wall-clock budget, with the engine's clock stubbed."""
    ticks = iter([0.0, 5.0, 100.0, 100.0, 100.0])
    original = engine._now
    engine._now = lambda: next(ticks)
    try:
        store = RecordingStore(
            Run("r", budget_max_wall_seconds=50),
            [Step("s1", "model_call"), Step("s2", "model_call")],
        )
        trace: dict[str, Any] = {}
        _drive(store, _registry(), trace)
        trace["calls"] = store.calls
        return trace
    finally:
        engine._now = original


def record_all() -> dict[str, Any]:
    traces = scenarios()
    traces["wall_budget_pauses"] = wall_scenario()
    return traces


if __name__ == "__main__":
    json.dump(record_all(), sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")
