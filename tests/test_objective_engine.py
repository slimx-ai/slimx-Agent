"""Objective mode: a decider proposes actions; the engine gates, admits, invokes and stops them."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest

from slimx_agent import contracts, engine
from slimx_agent.actions import EffectLevel
from slimx_agent.mandate import Budgets, Mandate, ResourceScope, Verdict
from slimx_agent.objective import (
    ACT,
    FINISH,
    AdmissionRefused,
    Decision,
    DecisionContext,
    DecisionFailed,
    DriveConfigurationError,
    FinishVerdict,
    Guidance,
    LeaseLost,
    Observation,
    ProgressSignature,
    Usage,
    action_digest,
)
from slimx_agent.store import UNSET
from slimx_agent.tools import (
    StepActionPrepared,
    StepExecutionError,
    StepOutcomeUnknown,
    ToolRegistry,
)

ALL_GRANTS = list(contracts.GRANTABLE_TOOLS)


@dataclass
class Run:
    id: str = "r"
    status: str = "planned"
    approval_policy: str | None = "auto_complete"
    auto_approve: bool = False
    allowed_tools_json: list[str] | None = field(default_factory=lambda: list(ALL_GRANTS))
    drive_mode: str | None = "objective"


@dataclass
class Step:
    id: str
    type: str
    title: str = "action"
    status: str = "pending"
    requires_approval: bool = False
    error: str | None = None
    output_refs: dict[str, Any] | None = None
    arguments: dict[str, Any] | None = None


@dataclass
class Store:
    run: Run
    steps: list[Step] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    _seq: itertools.count = field(default_factory=lambda: itertools.count(1))
    handler_context: Any = "ctx"

    def get_run(self, run_id):
        return self.run

    def get_steps(self, run_id):
        return list(self.steps)

    def get_step(self, step_id):
        return next((s for s in self.steps if s.id == step_id), None)

    def set_run_status(self, run, status):
        self.run.status = status
        return self.run

    def set_step_state(self, step_id, status, *, error=UNSET, output_refs=UNSET):
        step = self.get_step(step_id)
        assert step is not None
        step.status = status
        if error is not UNSET:
            step.error = error
        if output_refs is not UNSET:
            step.output_refs = output_refs
        return step

    def rollback(self):
        pass

    def append_event(self, run_id, type, *, step_id=None, payload=None, commit=True):
        event = {
            "sequence": next(self._seq),
            "type": type,
            "agent_step_id": step_id,
            "payload_json": payload,
        }
        self.events.append(event)
        return event

    def next_sequence(self, run_id):
        return len(self.events) + 1

    def drained_events(self, run_id, after_sequence):
        return [e for e in self.events if e["sequence"] > after_sequence]

    def types(self) -> list[str]:
        return [e["type"] for e in self.events]

    def payloads(self, event_type: str) -> list[dict[str, Any]]:
        return [e["payload_json"] for e in self.events if e["type"] == event_type]


def _mandate(**overrides: Any) -> Mandate:
    values: dict[str, Any] = {
        "brief_digest": "sha256:brief",
        "actor": "member-1",
        "auto_level": EffectLevel.L2,
        "grants": frozenset(ALL_GRANTS),
        "scope": ResourceScope(
            file_globs=("src/**",), protected_paths=("tests/**",), allowed_commands=("pytest",)
        ),
    }
    values.update(overrides)
    return Mandate(**values)


class Host:
    """An in-memory objective host. The signature changes whenever an action completes, unless
    ``frozen_signature`` is set."""

    def __init__(self, store: Store, mandate: Mandate | None = None) -> None:
        self.store = store
        self.mandate_value = mandate or _mandate()
        self.guidance: list[Guidance] = []
        self.applied: list[tuple[list[str], str]] = []
        self.frozen_signature = False
        self.usage_value: Usage | None = None
        self.accept_finish = True
        self.refuse_admission: set[str] = set()
        self.admitted: list[tuple[str, Verdict]] = []
        self.observed: list[Observation] = []
        self.retried: list[str] = []
        self.lease_lost = False
        self.finish_calls = 0

    def mandate(self, run):
        return self.mandate_value

    def pending_guidance(self, run):
        return list(self.guidance)

    def guidance_applied(self, run, guidance_ids, decision_id):
        self.applied.append((list(guidance_ids), decision_id))
        self.guidance = [g for g in self.guidance if g.id not in guidance_ids]

    def progress_signature(self, run):
        done = (
            0 if self.frozen_signature else sum(s.status == "completed" for s in self.store.steps)
        )
        return ProgressSignature(f"ws-{done}", frozenset(), "work")

    def usage(self, run):
        return self.usage_value

    def verify_finish(self, run, decision):
        self.finish_calls += 1
        return FinishVerdict(self.accept_finish, "" if self.accept_finish else "checks fail")

    def admit(self, run, step, verdict):
        if step.id in self.refuse_admission:
            raise AdmissionRefused("receipt refused")
        self.admitted.append((step.id, verdict))

    def observe(self, run, step, observation):
        self.observed.append(observation)

    def retry(self, run, step):
        self.retried.append(step.id)
        step.status = "pending"
        return step

    def check_lease(self):
        if self.lease_lost:
            raise LeaseLost("lease lost")


Spec = tuple[Any, ...] | Callable[[DecisionContext], Any]


class Decider:
    """Plays a script: ("act", [(type, arguments), ...]), ("finish",), ("blocked",), ("fail",),
    ("weird",), or a callable for anything else."""

    def __init__(self, store: Store, script: list[Spec]) -> None:
        self.store = store
        self.script = list(script)
        self.contexts: list[DecisionContext] = []
        self.counter = itertools.count(1)

    def decide(self, run, context):
        self.contexts.append(context)
        spec = self.script.pop(0) if self.script else ("blocked",)
        if callable(spec):
            return spec(context)
        kind = spec[0]
        decision_id = f"d{len(self.contexts)}"
        if kind == "fail":
            raise DecisionFailed("model refused")
        if kind == ACT:
            actions = []
            for step_type, arguments in spec[1]:
                step = Step(f"a{next(self.counter)}", step_type, arguments=arguments)
                self.store.steps.append(step)
                actions.append(step)
            return Decision(ACT, decision_id, tuple(actions), independent=len(spec) > 2)
        return Decision(kind, decision_id)


def _registry(**handlers: Any) -> ToolRegistry[Any, Any, Any, Any]:
    registry: ToolRegistry[Any, Any, Any, Any] = ToolRegistry()

    def ok(ctx, run, step, profile):
        return {"ref": step.id}

    for name in ("model_call", "write_file", "run_command", "web_search", "mcp_call"):
        registry.register(name, handlers.get(name, ok))
    return registry


def _drive(store, host, decider, registry=None, ends=None):
    yielded = list(
        engine.execute_run_events(
            store,
            registry or _registry(),
            store.run,
            profile="profile",
            decider=decider,
            host=host,
            on_run_end=(lambda run, status: ends.append(status)) if ends is not None else None,
        )
    )
    return [payload["type"] for _kind, payload in yielded]


def _setup(script, **host_overrides):
    store = Store(Run())
    host = Host(store, **host_overrides)
    return store, host, Decider(store, script)


WRITE = ("write_file", {"path": "src/app.py", "content": "print(1)"})


def test_decide_act_observe_finish_completes_the_run():
    store, host, decider = _setup(
        [("act", [WRITE, ("run_command", {"argv": ["pytest"]})]), ("finish",)]
    )
    ends: list[str] = []
    streamed = _drive(store, host, decider, ends=ends)
    assert store.run.status == "completed" and ends == ["completed"]
    assert [s.status for s in store.steps] == ["completed", "completed"]
    assert store.types() == [
        contracts.DECISION_MADE,
        contracts.APPROVAL_GRANTED,
        contracts.STEP_STARTED,
        contracts.STEP_COMPLETED,
        contracts.APPROVAL_GRANTED,
        contracts.STEP_STARTED,
        contracts.STEP_COMPLETED,
        contracts.DECISION_MADE,
        contracts.RUN_COMPLETED,
    ]
    assert streamed == store.types()
    granted = store.payloads(contracts.APPROVAL_GRANTED)[0]
    assert granted == {
        "auto": True,
        "policy": "mandate",
        "level": 2,
        "reason_code": "admitted",
        "mandate_digest": host.mandate_value.digest(),
    }
    first, second = store.payloads(contracts.DECISION_MADE)
    assert first["kind"] == ACT and first["action_ids"] == ["a1", "a2"]
    assert first["action_digests"] == [
        action_digest("write_file", WRITE[1]),
        action_digest("run_command", {"argv": ["pytest"]}),
    ]
    assert second == {**second, "kind": FINISH, "accepted": True, "unchanged": 0}
    assert [a for a, _v in host.admitted] == ["a1", "a2"]
    assert [o.status for o in host.observed] == ["completed", "completed"]
    assert host.observed[0].output_refs == {"ref": "a1"}
    assert decider.contexts[0].iteration == 1 and decider.contexts[1].executed_actions == 2
    assert decider.contexts[0].mandate_digest == host.mandate_value.digest()


def test_an_out_of_scope_action_parks_and_runs_after_a_member_approves():
    store, host, decider = _setup(
        [("act", [("write_file", {"path": "tests/test_app.py"})]), ("finish",)]
    )
    _drive(store, host, decider)
    assert store.run.status == "awaiting_approval"
    assert store.steps[0].status == "awaiting_approval"
    asked = store.payloads(contracts.MANDATE_ASKED)[0]
    assert asked["reason_code"] == "protected_path" and asked["level"] == 2
    required = store.payloads(contracts.APPROVAL_REQUIRED)[0]
    assert "protected file" in required["reason"]
    # A second drive without a decision keeps it parked and writes no second ask.
    store.run.status = "planned"
    _drive(store, host, decider)
    assert store.types().count(contracts.MANDATE_ASKED) == 1
    # The member approves (host route): it runs without an automatic admission.
    store.steps[0].status = "approved"
    store.run.status = "planned"
    _drive(store, host, decider)
    assert store.run.status == "completed"
    assert host.admitted == []


def test_a_mandate_revision_re_evaluates_a_parked_action():
    store, host, decider = _setup(
        [("act", [("write_file", {"path": "docs/guide.md"})]), ("finish",)]
    )
    _drive(store, host, decider)
    assert store.payloads(contracts.MANDATE_ASKED)[0]["reason_code"] == "out_of_scope"
    host.mandate_value = _mandate(scope=ResourceScope(file_globs=("src/**", "docs/**")))
    store.run.status = "planned"
    _drive(store, host, decider)
    assert store.run.status == "completed"
    assert [a for a, _ in host.admitted] == ["a1"]


@pytest.mark.parametrize(
    ("action", "code"),
    [
        (("run_command", {"argv": ["pytest"]}), "grant_missing"),
        (("run_command", {"argv": ["pytest"], "command": "x"}), "invalid_arguments"),
        (("data_query", {}), "unregistered"),
        (("teleport", {}), "unregistered"),
    ],
)
def test_refused_actions_are_skipped_and_the_decider_sees_them(action, code):
    store, host, decider = _setup([("act", [action]), ("finish",)])
    if code == "grant_missing":
        host.mandate_value = _mandate(grants=frozenset())
    _drive(store, host, decider)
    assert store.steps[0].status == "skipped"
    assert store.payloads(contracts.MANDATE_REFUSED) == [{"type": action[0], "reason_code": code}]
    skip = store.payloads(contracts.STEP_SKIPPED)[0]["reason"]
    assert ("was not enabled" in skip) if code == "grant_missing" else skip
    assert store.run.status == "completed"


def test_hard_gates_and_consent_always_ask_even_at_the_automatic_level():
    store, host, decider = _setup([("act", [("mcp_call", {})])])
    _drive(store, host, decider)
    assert store.payloads(contracts.MANDATE_ASKED)[0]["reason_code"] == "hard_gate"
    store2, host2, decider2 = _setup([("act", [("web_search", {"query": "x"})]), ("finish",)])
    _drive(store2, host2, decider2)
    assert store2.payloads(contracts.MANDATE_ASKED)[0]["reason_code"] == "consent_required"
    store3, host3, decider3 = _setup([("act", [("web_search", {"query": "x"})]), ("finish",)])
    host3.mandate_value = _mandate(consented=frozenset({"web_search"}))
    _drive(store3, host3, decider3)
    assert store3.run.status == "completed"


def test_the_strict_policy_asks_before_every_action():
    store, host, decider = _setup([("act", [("model_call", {})])])
    host.mandate_value = _mandate(auto_level=None)
    _drive(store, host, decider)
    assert store.payloads(contracts.MANDATE_ASKED)[0]["reason_code"] == "every_action"


def test_a_host_refused_admission_parks_for_a_member():
    store, host, decider = _setup([("act", [WRITE])])
    host.refuse_admission = {"a1"}
    _drive(store, host, decider)
    assert store.run.status == "awaiting_approval"
    assert store.payloads(contracts.MANDATE_ASKED)[0]["reason_code"] == "host_refused"


@pytest.mark.parametrize(
    ("budgets", "usage", "limit"),
    [
        (Budgets(max_actions=1), None, "actions"),
        (Budgets(max_decisions=1), None, "decisions"),
        (Budgets(max_tokens=100), Usage(tokens=150), "tokens"),
        (Budgets(max_cost=0.5), Usage(cost=0.75), "cost"),
    ],
)
def test_typed_budgets_pause_with_their_limit(budgets, usage, limit):
    script = [
        ("act", [("model_call", {"n": 1}), ("model_call", {"n": 2})]),
        ("act", [("model_call", {"n": 3})]),
    ]
    store, host, decider = _setup(script)
    host.mandate_value = _mandate(budgets=budgets)
    if usage is not None:
        host.usage_value = usage
        decider.script.insert(0, ("act", [("model_call", {"n": 0})]))
    _drive(store, host, decider)
    assert store.run.status == "paused"
    exhausted = store.payloads(contracts.BUDGET_EXHAUSTED)[-1]
    assert exhausted["limit"] == limit
    paused = store.payloads(contracts.RUN_PAUSED)[-1]
    assert paused["reason_code"] == "budget_exhausted" and paused["limit"] == limit


def test_usage_within_budget_or_unreported_does_not_pause():
    store, host, decider = _setup([("act", [("model_call", {})]), ("finish",)])
    host.mandate_value = _mandate(budgets=Budgets(max_tokens=100, max_cost=1.0))
    host.usage_value = Usage(tokens=10, cost=None)
    _drive(store, host, decider)
    assert store.run.status == "completed"
    store2, host2, decider2 = _setup([("finish",)])
    host2.mandate_value = _mandate(budgets=Budgets(max_tokens=100))
    _drive(store2, host2, decider2)
    assert store2.run.status == "completed"


def test_the_wall_budget_pauses_at_a_decision_and_at_an_action(monkeypatch):
    ticks = iter([0.0, 10.0, 100.0, 100.0])
    monkeypatch.setattr(engine, "_now", lambda: next(ticks))
    store, host, decider = _setup([("act", [("model_call", {})])])
    host.mandate_value = _mandate(budgets=Budgets(max_wall_seconds=50))
    _drive(store, host, decider)
    assert store.payloads(contracts.BUDGET_EXHAUSTED)[-1]["limit"] == "wall_seconds"
    ticks2 = iter([0.0, 100.0])
    monkeypatch.setattr(engine, "_now", lambda: next(ticks2))
    store2, host2, decider2 = _setup([])
    host2.mandate_value = _mandate(budgets=Budgets(max_wall_seconds=50))
    _drive(store2, host2, decider2)
    assert store2.payloads(contracts.BUDGET_EXHAUSTED)[-1]["limit"] == "wall_seconds"
    assert decider2.contexts == []


def test_unchanged_progress_signatures_pause_with_no_progress():
    script = [("act", [("model_call", {"n": n})]) for n in range(5)]
    store, host, decider = _setup(script)
    host.frozen_signature = True
    _drive(store, host, decider)
    assert store.run.status == "paused"
    assert store.payloads(contracts.NO_PROGRESS) == [{"reason_code": "no_progress", "unchanged": 2}]
    assert store.payloads(contracts.RUN_PAUSED)[-1]["reason_code"] == "no_progress"
    assert len(decider.contexts) == 2


def test_a_repeated_action_under_an_unchanged_signature_pauses_at_once():
    script = [("act", [("model_call", {"same": True})])] * 3
    store, host, decider = _setup(script)
    host.frozen_signature = True
    host.mandate_value = _mandate(budgets=Budgets(no_progress_limit=5))
    _drive(store, host, decider)
    assert store.payloads(contracts.NO_PROGRESS)[-1]["reason_code"] == "repeated_action"
    assert store.payloads(contracts.RUN_PAUSED)[-1]["reason_code"] == "repeated_action"


def test_loop_state_survives_a_resume_through_the_decision_log():
    store, host, decider = _setup([("act", [("model_call", {"n": 1})]), ("blocked",)])
    host.frozen_signature = True
    _drive(store, host, decider)
    assert store.payloads(contracts.RUN_PAUSED)[-1]["reason_code"] == "decider_blocked"
    # A fresh drive (as after a worker loss) restores the count and the last signature.
    store.run.status = "planned"
    decider.script = [("act", [("model_call", {"n": 2})])]
    _drive(store, host, decider)
    assert store.payloads(contracts.NO_PROGRESS)[-1] == {
        "reason_code": "no_progress",
        "unchanged": 2,
    }
    assert decider.contexts[-1].iteration == 2


def test_guidance_reaches_the_decision_and_is_recorded_as_applied():
    store, host, decider = _setup([("finish",)])
    host.guidance = [Guidance("g1", "prefer small commits")]
    _drive(store, host, decider)
    assert decider.contexts[0].guidance == (Guidance("g1", "prefer small commits"),)
    assert host.applied == [(["g1"], "d1")]
    assert store.payloads(contracts.GUIDANCE_APPLIED) == [
        {"guidance_ids": ["g1"], "decision_id": "d1"}
    ]
    assert store.types().index(contracts.DECISION_MADE) < store.types().index(
        contracts.GUIDANCE_APPLIED
    )


def test_guidance_at_an_action_boundary_supersedes_actions_not_yet_started():
    store = Store(Run())
    host = Host(store)

    def first_handler(ctx, run, step, profile):
        if step.id == "a1":
            host.guidance = [Guidance("g1", "stop, use the other file")]
        return {"ok": True}

    decider = Decider(
        store, [("act", [("model_call", {"n": 1}), ("model_call", {"n": 2})]), ("finish",)]
    )
    _drive(store, host, decider, registry=_registry(model_call=first_handler))
    assert [s.status for s in store.steps] == ["completed", "skipped"]
    skipped = store.payloads(contracts.STEP_SKIPPED)[0]
    assert skipped["reason_code"] == "superseded_by_guidance"
    assert decider.contexts[1].superseded_action_ids == ("a2",)
    assert decider.contexts[1].guidance[0].id == "g1"
    assert store.run.status == "completed"


def test_a_replay_safe_unknown_outcome_is_retried_once_with_a_record():
    calls = {"n": 0}

    def flaky(ctx, run, step, profile):
        calls["n"] += 1
        if calls["n"] == 1:
            raise StepOutcomeUnknown("lost")
        return {"ok": True}

    store, host, decider = _setup([("act", [("model_call", {})]), ("finish",)])
    _drive(store, host, decider, registry=_registry(model_call=flaky))
    assert host.retried == ["a1"]
    assert store.payloads(contracts.ACTION_RETRIED) == [
        {"type": "model_call", "reason_code": "outcome_unknown"}
    ]
    assert store.run.status == "completed"


def test_a_second_unknown_or_a_manual_class_unknown_ends_the_drive():
    def lost(ctx, run, step, profile):
        raise StepOutcomeUnknown("lost")

    store, host, decider = _setup([("act", [("model_call", {})])])
    with pytest.raises(StepOutcomeUnknown):
        _drive(store, host, decider, registry=_registry(model_call=lost))
    assert host.retried == ["a1"]
    store2, host2, decider2 = _setup([("act", [WRITE])])
    with pytest.raises(StepOutcomeUnknown):
        _drive(store2, host2, decider2, registry=_registry(write_file=lost))
    assert host2.retried == []
    store3, host3, decider3 = _setup(
        [("act", [("run_command", {"argv": ["pytest"], "apply": True})])]
    )
    with pytest.raises(StepOutcomeUnknown):
        _drive(store3, host3, decider3, registry=_registry(run_command=lost))
    assert host3.retried == []


def test_an_offline_command_with_invalid_arguments_is_never_treated_as_replay_safe():
    drive = engine._ObjectiveDrive(
        Store(Run()),
        _registry(),
        Decider(Store(Run()), []),
        Host(Store(Run())),
        contracts.BUILTIN_ACTIONS,
        None,
    )
    run_command = contracts.BUILTIN_ACTIONS.get("run_command")
    assert drive._replay_safe(run_command, {"argv": ["pytest"]}) is True
    assert drive._replay_safe(run_command, {"argv": ["pytest"], "bogus": 1}) is False
    assert drive._replay_safe(None, {}) is False


def test_a_lost_lease_ends_the_drive_before_anything_is_dispatched():
    store, host, decider = _setup([("act", [WRITE])])
    host.lease_lost = True
    with pytest.raises(LeaseLost):
        _drive(store, host, decider)
    assert decider.contexts == []
    # The lease is also checked before each dispatch, approved or automatically admitted.
    for status in ("approved", "pending"):
        store2, host2, decider2 = _setup([])
        store2.steps.append(Step("x1", "model_call", status=status))
        host2.lease_lost = True
        with pytest.raises(LeaseLost):
            _drive(store2, host2, decider2)
        assert store2.steps[0].status == status
        assert host2.admitted == []


@pytest.mark.parametrize(
    ("spec", "reason_code"),
    [
        (("blocked",), "decider_blocked"),
        (("fail",), "decider_failed"),
        (("weird",), "decider_failed"),
        (("act", []), "no_action"),
    ],
)
def test_a_decider_that_cannot_continue_pauses_honestly(spec, reason_code):
    store, host, decider = _setup([spec])
    _drive(store, host, decider)
    assert store.run.status == "paused"
    assert store.payloads(contracts.RUN_PAUSED)[-1]["reason_code"] == reason_code


def test_a_rejected_finish_continues_the_loop():
    store, host, decider = _setup([("finish",), ("act", [("model_call", {})]), ("finish",)])
    host.accept_finish = False

    def accept_later(context):
        host.accept_finish = True
        return Decision(FINISH, "d3")

    decider.script[2] = accept_later
    _drive(store, host, decider)
    assert store.run.status == "completed"
    kinds = [(p["kind"], p.get("accepted")) for p in store.payloads(contracts.DECISION_MADE)]
    assert kinds == [(FINISH, False), (ACT, None), (FINISH, True)]
    assert host.finish_calls == 2


def test_an_independent_batch_is_recorded_but_runs_one_action_at_a_time():
    store, host, decider = _setup(
        [("act", [("model_call", {"n": 1}), ("model_call", {"n": 2})], "independent"), ("finish",)]
    )
    _drive(store, host, decider)
    assert store.payloads(contracts.DECISION_MADE)[0]["independent"] is True
    starts = [i for i, t in enumerate(store.types()) if t == contracts.STEP_STARTED]
    completes = [i for i, t in enumerate(store.types()) if t == contracts.STEP_COMPLETED]
    assert starts[0] < completes[0] < starts[1] < completes[1]


def test_a_failed_action_is_observed_and_the_run_continues():
    def boom(ctx, run, step, profile):
        raise StepExecutionError("compile error")

    store, host, decider = _setup([("act", [WRITE]), ("finish",)])
    _drive(store, host, decider, registry=_registry(write_file=boom))
    assert store.steps[0].status == "failed"
    assert host.observed[0].status == "failed"
    assert store.run.status == "completed"
    assert contracts.RUN_FAILED not in store.types()


def test_a_prepared_action_re_enters_the_policy_and_a_parked_one_stops():
    calls = {"n": 0}

    def prepare_then_write(ctx, run, step, profile):
        calls["n"] += 1
        if calls["n"] == 1:
            step.status = "pending"
            raise StepActionPrepared("prepared")
        return {"written": True}

    store, host, decider = _setup([("act", [WRITE]), ("finish",)])
    _drive(store, host, decider, registry=_registry(write_file=prepare_then_write))
    assert store.run.status == "completed"
    assert [a for a, _ in host.admitted] == ["a1", "a1"]

    def park(ctx, run, step, profile):
        step.status = "awaiting_approval"
        raise StepActionPrepared("prepared for review")

    store2, host2, decider2 = _setup([("act", [WRITE])])
    _drive(store2, host2, decider2, registry=_registry(write_file=park))
    assert store2.steps[0].status == "awaiting_approval"
    assert host2.observed == []


def test_a_running_action_is_re_entered_only_while_it_keeps_its_grant_and_descriptor():
    store, host, decider = _setup([("finish",)])
    store.steps.append(Step("x1", "run_command", status="running", arguments={"argv": ["pytest"]}))
    _drive(store, host, decider)
    assert store.steps[0].status == "completed"
    store2, host2, decider2 = _setup([])
    host2.mandate_value = _mandate(grants=frozenset())
    store2.steps.append(Step("x1", "run_command", status="running", arguments={"argv": ["pytest"]}))
    with pytest.raises(engine.RunningStepNotPermitted):
        _drive(store2, host2, decider2)
    store3, host3, decider3 = _setup([])
    store3.steps.append(Step("x1", "teleport", status="running"))
    with pytest.raises(engine.RunningStepNotPermitted, match="no registered descriptor"):
        _drive(store3, host3, decider3)


def test_a_pause_during_an_action_and_an_unknown_status_are_honored():
    def pause(ctx, run, step, profile):
        run.status = "paused"
        return {}

    store, host, decider = _setup([("act", [("model_call", {}), ("model_call", {"n": 2})])])
    _drive(store, host, decider, registry=_registry(model_call=pause))
    assert store.run.status == "paused" and store.steps[1].status == "pending"
    store2, host2, decider2 = _setup([])
    store2.steps.append(Step("x1", "model_call", status="queued"))
    with pytest.raises(engine.UnknownStepStatus):
        _drive(store2, host2, decider2)


def test_cancel_during_the_last_action_is_not_overwritten_by_a_finish():
    def cancel(ctx, run, step, profile):
        run.status = "cancelled"
        return {}

    store, host, decider = _setup([("act", [("model_call", {})]), ("finish",)])
    _drive(store, host, decider, registry=_registry(model_call=cancel))
    assert store.run.status == "cancelled"
    assert decider.contexts and len(decider.contexts) == 1


def test_an_objective_run_needs_a_decider_and_a_known_drive_mode():
    store = Store(Run())
    with pytest.raises(DriveConfigurationError):
        list(engine.execute_run_events(store, _registry(), store.run, profile=None))
    assert store.events == []
    store.run.drive_mode = "telepathy"
    with pytest.raises(DriveConfigurationError, match="unknown drive mode"):
        engine.execute_run(store, _registry(), store.run, profile=None)
    assert engine.drive_mode(object()) == contracts.DRIVE_PLAN


def test_execute_run_forwards_the_objective_seams_and_terminal_runs_do_nothing():
    store, host, decider = _setup([("finish",)])
    final = engine.execute_run(
        store, _registry(), store.run, profile=None, decider=decider, host=host
    )
    assert final.status == "completed"
    before = list(store.events)
    engine.execute_run(store, _registry(), store.run, profile=None, decider=decider, host=host)
    assert store.events == before


def test_plan_runs_reject_nothing_new_and_the_strict_policy_parks_every_step():
    store = Store(Run(drive_mode=None, approval_policy="every_action"), [Step("s1", "model_call")])
    engine.execute_run(store, _registry(), store.run, profile=None)
    assert store.run.status == "awaiting_approval"
    assert store.types() == [contracts.APPROVAL_REQUIRED]
