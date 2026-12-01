"""Objective mode: a decider proposes actions; the engine gates, admits, invokes and stops them."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest

from slimx_agent import contracts, engine
from slimx_agent.actions import EffectLevel, ResourceClaims, action_digest
from slimx_agent.mandate import Budgets, Mandate, ResourceScope, Verdict
from slimx_agent.objective import (
    ACT,
    FINISH,
    AdmissionRefused,
    Decision,
    DecisionContext,
    DecisionFailed,
    DecisionOutcomeUnknown,
    DriveConfigurationError,
    FinishVerdict,
    Guidance,
    LeaseLost,
    Observation,
    ProgressSignature,
    Usage,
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


class StepWithoutArguments:
    """A host step view that keeps its parameters elsewhere (no ``arguments``)."""

    def __init__(self, step_id: str, step_type: str, params: dict[str, Any]) -> None:
        self.id, self.type, self.title = step_id, step_type, "action"
        self.status, self.requires_approval = "pending", False
        self.error: str | None = None
        self.output_refs: dict[str, Any] | None = None
        self.params_json = params


@dataclass
class Store:
    run: Run
    steps: list[Any] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    _seq: itertools.count = field(default_factory=lambda: itertools.count(1))
    handler_context: Any = "ctx"
    writes: int = 0

    def get_run(self, run_id):
        return self.run

    def get_steps(self, run_id):
        return list(self.steps)

    def get_step(self, step_id):
        return next((s for s in self.steps if s.id == step_id), None)

    def set_run_status(self, run, status):
        self.writes += 1
        self.run.status = status
        return self.run

    def set_step_state(self, step_id, status, *, error=UNSET, output_refs=UNSET):
        self.writes += 1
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
        self.writes += 1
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
        self.claims: dict[str, ResourceClaims | None] = {}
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

    def resolve_claims(self, run, step):
        return self.claims.get(step.id)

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

    for name in (
        "model_call",
        "write_file",
        "run_command",
        "web_search",
        "mcp_call",
        "apply_patch_sandbox",
    ):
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
        "mandate_digest": host.mandate_value.effective("auto_complete").digest(),
        "action_digest": action_digest("write_file", WRITE[1]),
    }
    first, second = store.payloads(contracts.DECISION_MADE)
    assert first["kind"] == ACT and first["action_ids"] == ["a1", "a2"]
    assert first["action_digests"] == [
        action_digest("write_file", WRITE[1]),
        action_digest("run_command", {"argv": ["pytest"]}),
    ]
    assert second == {**second, "kind": FINISH, "accepted": True, "unchanged": 0}
    assert [a for a, _v in host.admitted] == ["a1", "a2"]
    assert host.admitted[0][1].action_digest == granted["action_digest"]
    assert [o.status for o in host.observed] == ["completed", "completed"]
    assert host.observed[0].output_refs == {"ref": "a1"}
    assert decider.contexts[0].iteration == 1 and decider.contexts[1].executed_actions == 2


def test_an_out_of_scope_action_parks_and_runs_after_a_member_approves():
    store, host, decider = _setup(
        [("act", [("write_file", {"path": "tests/test_app.py"})]), ("finish",)]
    )
    _drive(store, host, decider)
    assert store.run.status == "awaiting_approval"
    assert store.steps[0].status == "awaiting_approval"
    asked = store.payloads(contracts.MANDATE_ASKED)[0]
    assert asked["reason_code"] == "protected_path" and asked["level"] == 2
    assert asked["action_digest"] == action_digest("write_file", {"path": "tests/test_app.py"})
    required = store.payloads(contracts.APPROVAL_REQUIRED)[0]
    assert "protected file" in required["reason"]
    # A second drive without a decision keeps it parked and writes no second ask.
    store.run.status = "planned"
    _drive(store, host, decider)
    assert store.types().count(contracts.MANDATE_ASKED) == 1
    # The member approves under the same mandate: it runs, carried by the member's decision.
    store.steps[0].status = "approved"
    store.run.status = "planned"
    _drive(store, host, decider)
    assert store.run.status == "completed"
    assert host.admitted == []


def test_an_approval_given_under_another_mandate_is_asked_again():
    store, host, decider = _setup([("act", [("write_file", {"path": "docs/x.md"})]), ("finish",)])
    host.mandate_value = _mandate(auto_level=EffectLevel.L0)
    _drive(store, host, decider)
    first_ask = store.payloads(contracts.MANDATE_ASKED)[0]
    # The member approves, then the scope narrows before the action ran: the approval no longer
    # binds, so the action is evaluated again and asked again under the new mandate.
    store.steps[0].status = "approved"
    store.run.status = "planned"
    host.mandate_value = _mandate(
        scope=ResourceScope(file_globs=("src/**",), protected_paths=("docs/**",))
    )
    _drive(store, host, decider)
    assert store.steps[0].status == "awaiting_approval"
    second_ask = store.payloads(contracts.MANDATE_ASKED)[-1]
    assert second_ask["reason_code"] == "protected_path"
    assert second_ask["mandate_digest"] != first_ask["mandate_digest"]
    assert store.types().count(contracts.APPROVAL_REQUIRED) == 2


def test_an_approved_action_with_no_binding_is_evaluated_like_any_other():
    store, host, decider = _setup([("finish",)])
    store.steps.append(Step("x1", "write_file", status="approved", arguments={"path": "src/a.py"}))
    host.mandate_value = _mandate(auto_level=None)
    _drive(store, host, decider)
    assert store.steps[0].status == "awaiting_approval"
    assert store.payloads(contracts.MANDATE_ASKED)[0]["reason_code"] == "every_action"
    # Under a mandate that admits it, it is admitted (bound) without a state change, and runs.
    store2, host2, decider2 = _setup([("finish",)])
    store2.steps.append(Step("x1", "write_file", status="approved", arguments={"path": "src/a.py"}))
    _drive(store2, host2, decider2)
    assert [a for a, _ in host2.admitted] == ["x1"]
    assert store2.steps[0].status == "completed"
    # A refused re-admission parks it.
    store3, host3, decider3 = _setup([])
    store3.steps.append(Step("x1", "write_file", status="approved", arguments={"path": "src/a.py"}))
    host3.refuse_admission = {"x1"}
    _drive(store3, host3, decider3)
    assert store3.steps[0].status == "awaiting_approval"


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


def test_a_parked_action_is_asked_again_when_the_mandate_changes_but_still_asks():
    store, host, decider = _setup([("act", [("write_file", {"path": "docs/guide.md"})])])
    _drive(store, host, decider)
    host.mandate_value = _mandate(
        scope=ResourceScope(file_globs=("src/**",), protected_paths=("docs/**",))
    )
    store.run.status = "planned"
    _drive(store, host, decider)
    codes = [p["reason_code"] for p in store.payloads(contracts.MANDATE_ASKED)]
    assert codes == ["out_of_scope", "protected_path"]
    assert store.types().count(contracts.APPROVAL_REQUIRED) == 1


@pytest.mark.parametrize(
    ("action", "code"),
    [(WRITE, "out_of_scope"), (("run_command", {"argv": ["pytest"]}), "command_not_in_scope")],
)
def test_an_empty_in_process_scope_asks_for_every_write_and_command(action, code):
    store, host, decider = _setup([("act", [action])], mandate=_mandate(scope=ResourceScope()))
    _drive(store, host, decider)
    assert store.run.status == "awaiting_approval"
    assert host.admitted == []
    assert store.payloads(contracts.MANDATE_ASKED)[0]["reason_code"] == code


@pytest.mark.parametrize(
    ("action", "code"),
    [
        (("run_command", {"argv": ["pytest"]}), "grant_missing"),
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


@pytest.mark.parametrize(
    ("action", "code"),
    [
        (("run_command", {"argv": ["pytest"], "command": "x"}), "claims_unestablished"),
        (("write_file", {"file_path": "tests/t.py"}), "claims_unestablished"),
        (("write_file", None), "claims_unestablished"),
        (("mcp_call", {}), "hard_gate"),
        (("web_search", {"query": "x"}), "consent_required"),
        (("model_call", {}), "every_action"),
    ],
)
def test_unestablished_hard_gated_or_strict_actions_ask(action, code):
    store, host, decider = _setup([("act", [action])])
    if code == "every_action":
        host.mandate_value = _mandate(auto_level=None)
    _drive(store, host, decider)
    assert store.run.status == "awaiting_approval"
    assert store.payloads(contracts.MANDATE_ASKED)[0]["reason_code"] == code
    assert host.admitted == []


def test_a_step_view_without_arguments_never_writes_automatically():
    store, host, decider = _setup([])

    def propose(context):
        step = StepWithoutArguments("a1", "write_file", {"path": "tests/test_x.py"})
        store.steps.append(step)
        return Decision(ACT, "d1", (step,))

    decider.script = [propose]
    _drive(store, host, decider)
    assert host.admitted == []
    assert store.payloads(contracts.MANDATE_ASKED)[0]["reason_code"] == "claims_unestablished"


@pytest.mark.parametrize(
    ("claims", "outcome"),
    [
        (ResourceClaims(writes=("src/a.py",)), "completed"),
        (ResourceClaims(writes=("src/a.py", "tests/t.py")), "protected_path"),
        (None, "claims_unestablished"),
    ],
)
def test_a_staged_write_is_checked_against_the_claims_the_host_resolves(claims, outcome):
    store, host, decider = _setup([("act", [("apply_patch_sandbox", {})]), ("finish",)])
    host.claims["a1"] = claims
    _drive(store, host, decider)
    if outcome == "completed":
        assert store.run.status == "completed"
    else:
        assert store.payloads(contracts.MANDATE_ASKED)[0]["reason_code"] == outcome


def test_consent_lets_a_per_use_read_run():
    store, host, decider = _setup([("act", [("web_search", {"query": "x"})]), ("finish",)])
    host.mandate_value = _mandate(consented=frozenset({"web_search"}))
    _drive(store, host, decider)
    assert store.run.status == "completed"


@pytest.mark.parametrize("policy", ["every_action", "manual", None])
def test_the_stored_policy_caps_the_mandate_in_objective_mode(policy):
    store, host, decider = _setup([("act", [WRITE]), ("finish",)])
    store.run.approval_policy = policy
    _drive(store, host, decider)
    assert host.admitted == []
    expected = "every_action" if policy == "every_action" else "above_level"
    assert store.payloads(contracts.MANDATE_ASKED)[0]["reason_code"] == expected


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
    host.usage_value = usage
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


def test_engine_ceilings_bound_a_mandate_that_clears_every_limit(monkeypatch):
    unbounded = Budgets(
        max_actions=None, max_decisions=None, max_wall_seconds=None, no_progress_limit=10**9
    )
    monkeypatch.setattr(engine, "ENGINE_MAX_DECISIONS_PER_DRIVE", 3)
    store, host, decider = _setup([("act", [("model_call", {"n": n})]) for n in range(10)])
    host.mandate_value = _mandate(budgets=unbounded)
    _drive(store, host, decider)
    assert store.payloads(contracts.RUN_PAUSED)[-1] == {
        **store.payloads(contracts.RUN_PAUSED)[-1],
        "reason_code": "engine_ceiling",
        "limit": "engine_decisions",
    }
    monkeypatch.setattr(engine, "ENGINE_MAX_ACTIONS_PER_DRIVE", 1)
    store2, host2, decider2 = _setup(
        [("act", [("model_call", {"n": 1}), ("model_call", {"n": 2})])]
    )
    host2.mandate_value = _mandate(budgets=unbounded)
    _drive(store2, host2, decider2)
    assert store2.payloads(contracts.RUN_PAUSED)[-1]["limit"] == "engine_actions"


def test_a_finish_rejected_again_and_again_pauses_with_a_typed_reason():
    store, host, decider = _setup([("finish",)] * 10)
    host.accept_finish = False
    host.frozen_signature = False
    host.mandate_value = _mandate(budgets=Budgets(no_progress_limit=100))
    _drive(store, host, decider)
    assert store.payloads(contracts.RUN_PAUSED)[-1]["reason_code"] == "finish_rejected"
    assert host.finish_calls == 3


def test_unchanged_progress_signatures_pause_with_no_progress():
    script = [("act", [("model_call", {"n": n})]) for n in range(5)]
    store, host, decider = _setup(script)
    host.frozen_signature = True
    _drive(store, host, decider)
    assert store.run.status == "paused"
    assert store.payloads(contracts.NO_PROGRESS) == [{"reason_code": "no_progress", "unchanged": 2}]
    assert store.payloads(contracts.RUN_PAUSED)[-1]["reason_code"] == "no_progress"
    assert len(decider.contexts) == 2


def test_guidance_clears_a_no_progress_pause():
    script = [("act", [("model_call", {"n": n})]) for n in range(5)]
    store, host, decider = _setup(script)
    host.frozen_signature = True
    _drive(store, host, decider)
    assert store.payloads(contracts.RUN_PAUSED)[-1]["reason_code"] == "no_progress"
    host.guidance = [Guidance("g1", "try a different approach")]
    decider.script = [("blocked",)]
    store.run.status = "planned"
    _drive(store, host, decider)
    assert decider.contexts[-1].guidance == (Guidance("g1", "try a different approach"),)
    assert host.applied == [(["g1"], "d3")]
    assert store.payloads(contracts.DECISION_MADE)[-1]["unchanged"] == 0


def test_a_repeated_action_under_an_unchanged_signature_pauses_at_once():
    script = [("act", [("model_call", {"same": True})])] * 3
    store, host, decider = _setup(script)
    host.frozen_signature = True
    host.mandate_value = _mandate(budgets=Budgets(no_progress_limit=5))
    _drive(store, host, decider)
    assert store.payloads(contracts.NO_PROGRESS)[-1]["reason_code"] == "repeated_action"
    assert store.payloads(contracts.RUN_PAUSED)[-1]["reason_code"] == "repeated_action"


def test_a_superseded_action_proposed_again_is_not_a_repeat():
    store, host, decider = _setup([])
    host.frozen_signature = True
    host.mandate_value = _mandate(budgets=Budgets(no_progress_limit=5))

    def first(context):
        step = Step("a1", "model_call", arguments={"q": 1})
        store.steps.append(step)
        host.guidance = [Guidance("g1", "yes, go ahead")]
        return Decision(ACT, "d1", (step,))

    def second(context):
        step = Step("a2", "model_call", arguments={"q": 1})
        store.steps.append(step)
        return Decision(ACT, "d2", (step,))

    decider.script = [first, second, ("finish",)]
    _drive(store, host, decider)
    assert [s.status for s in store.steps] == ["skipped", "completed"]
    assert store.run.status == "completed"


def test_loop_state_survives_a_resume_through_the_decision_log():
    store, host, decider = _setup([("act", [("model_call", {"n": 1})]), ("blocked",)])
    host.frozen_signature = True
    _drive(store, host, decider)
    assert store.payloads(contracts.RUN_PAUSED)[-1]["reason_code"] == "decider_blocked"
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


def test_the_retry_is_once_per_action_across_drives():
    def lost(ctx, run, step, profile):
        raise StepOutcomeUnknown("lost")

    store, host, decider = _setup([("act", [("model_call", {})])])
    for _ in range(4):
        store.run.status = "planned"
        with pytest.raises(StepOutcomeUnknown):
            _drive(store, host, decider, registry=_registry(model_call=lost))
    assert host.retried == ["a1"]
    assert store.types().count(contracts.ACTION_RETRIED) == 1


def test_a_manual_class_unknown_ends_the_drive_without_a_retry():
    def lost(ctx, run, step, profile):
        raise StepOutcomeUnknown("lost")

    store, host, decider = _setup([("act", [WRITE])])
    with pytest.raises(StepOutcomeUnknown):
        _drive(store, host, decider, registry=_registry(write_file=lost))
    assert host.retried == []
    store2, host2, decider2 = _setup(
        [("act", [("run_command", {"argv": ["pytest"], "apply": True})])]
    )
    with pytest.raises(StepOutcomeUnknown):
        _drive(store2, host2, decider2, registry=_registry(run_command=lost))
    assert host2.retried == []


def test_an_undeclared_handler_exception_is_an_unknown_outcome_not_a_failure():
    runs = {"n": 0}

    def half_commit(ctx, run, step, profile):
        runs["n"] += 1
        raise RuntimeError("connection reset after commit")

    store, host, decider = _setup([("act", [WRITE]), ("act", [WRITE]), ("finish",)])
    with pytest.raises(StepOutcomeUnknown, match="undeclared exception"):
        _drive(store, host, decider, registry=_registry(write_file=half_commit))
    assert runs["n"] == 1
    assert store.steps[0].status == "running"
    assert contracts.STEP_FAILED not in store.types()
    # A replay-safe action is retried once after the same kind of exception.
    calls = {"n": 0}

    def flaky(ctx, run, step, profile):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("socket closed")
        return {}

    store2, host2, decider2 = _setup([("act", [("model_call", {})]), ("finish",)])
    _drive(store2, host2, decider2, registry=_registry(model_call=flaky))
    assert host2.retried == ["a1"] and store2.run.status == "completed"


def test_a_lease_lost_inside_a_handler_propagates_untouched():
    def lose(ctx, run, step, profile):
        raise LeaseLost("gone")

    store, host, decider = _setup([("act", [("model_call", {})])])
    with pytest.raises(LeaseLost):
        _drive(store, host, decider, registry=_registry(model_call=lose))


def test_an_offline_command_with_invalid_arguments_is_never_treated_as_replay_safe():
    store = Store(Run())
    drive = engine._ObjectiveDrive(
        store,
        _registry(),
        Decider(store, []),
        Host(store),
        contracts.BUILTIN_ACTIONS,
        None,
    )
    run_command = contracts.BUILTIN_ACTIONS.get("run_command")
    assert drive._replay_safe(run_command, {"argv": ["pytest"]}) is True
    assert drive._replay_safe(run_command, {"argv": ["pytest"], "bogus": 1}) is False
    assert drive._replay_safe(run_command, None) is False
    assert drive._replay_safe(None, {}) is False


def test_a_lost_lease_ends_the_drive_before_anything_is_written():
    store, host, decider = _setup([("act", [WRITE])])
    host.lease_lost = True
    with pytest.raises(LeaseLost):
        _drive(store, host, decider)
    assert decider.contexts == [] and store.writes == 0
    for status in ("approved", "pending"):
        store2, host2, decider2 = _setup([])
        store2.steps.append(Step("x1", "model_call", status=status))
        host2.lease_lost = True
        with pytest.raises(LeaseLost):
            _drive(store2, host2, decider2)
        assert store2.steps[0].status == status
        assert host2.admitted == [] and store2.writes == 0


def test_a_lease_lost_during_the_decision_means_no_further_write():
    store, host, decider = _setup([])
    host.guidance = [Guidance("g1", "x")]

    def decide_and_lose(context):
        host.lease_lost = True
        step = Step("a1", "write_file", arguments={"path": "tests/t.py"})
        store.steps.append(step)
        return Decision(ACT, "d1", (step,))

    decider.script = [decide_and_lose]
    with pytest.raises(LeaseLost):
        _drive(store, host, decider)
    assert store.types() == []
    assert host.applied == []
    assert store.steps[0].status == "pending"


def test_a_lease_lost_between_writes_stops_the_next_write():
    store, host, decider = _setup([("act", [WRITE])])
    original = store.append_event

    def lose_after_decision(run_id, type, **kwargs):
        event = original(run_id, type, **kwargs)
        if type == contracts.DECISION_MADE:
            host.lease_lost = True
        return event

    store.append_event = lose_after_decision  # type: ignore[method-assign]
    with pytest.raises(LeaseLost):
        _drive(store, host, decider)
    assert store.types() == [contracts.DECISION_MADE]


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


@pytest.mark.parametrize(
    ("error", "reason_code"),
    [
        (ValueError("model client bug"), "decider_error"),
        (DecisionOutcomeUnknown("lost"), "decision_unobserved"),
    ],
)
def test_a_decider_exception_pauses_with_a_typed_reason(error, reason_code):
    store, host, decider = _setup([])

    def boom(context):
        raise error

    decider.script = [boom]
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


def test_rejected_finishes_are_counted_across_drives():
    store, host, decider = _setup([("finish",), ("finish",), ("fail",)])
    host.accept_finish = False
    host.mandate_value = _mandate(budgets=Budgets(no_progress_limit=100))
    _drive(store, host, decider)
    store.run.status = "planned"
    decider.script = [("finish",)]
    _drive(store, host, decider)
    assert store.payloads(contracts.RUN_PAUSED)[-1]["reason_code"] == "finish_rejected"


def test_an_independent_batch_is_recorded_but_runs_one_action_at_a_time():
    store, host, decider = _setup(
        [
            ("act", [("model_call", {"n": 1}), ("model_call", {"n": 2})], "independent"),
            ("finish",),
        ]
    )
    _drive(store, host, decider)
    assert store.payloads(contracts.DECISION_MADE)[0]["independent"] is True
    starts = [i for i, t in enumerate(store.types()) if t == contracts.STEP_STARTED]
    completes = [i for i, t in enumerate(store.types()) if t == contracts.STEP_COMPLETED]
    assert starts[0] < completes[0] < starts[1] < completes[1]


def test_a_declared_failure_is_observed_and_the_run_continues():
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
    assert len(decider.contexts) == 1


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


def test_plan_runs_park_every_step_under_the_strict_policy():
    store = Store(Run(drive_mode=None, approval_policy="every_action"), [Step("s1", "model_call")])
    engine.execute_run(store, _registry(), store.run, profile=None)
    assert store.run.status == "awaiting_approval"
    assert store.types() == [contracts.APPROVAL_REQUIRED]


def test_an_objective_only_action_in_a_plan_run_is_unsupported_as_in_0_21_0():
    store = Store(
        Run(drive_mode=None, approval_policy="auto_complete"),
        [Step("s1", "run_command", arguments={"argv": ["rm", "-rf", "."]})],
    )
    engine.execute_run(store, _registry(), store.run, profile=None)
    assert store.run.status == "failed"
    assert (
        store.payloads(contracts.STEP_FAILED)[0]["error"] == "Unsupported step type 'run_command'"
    )


def test_a_decider_that_loses_the_lease_ends_the_drive_without_a_write():
    store, host, decider = _setup([])

    def lose(context):
        raise LeaseLost("gone")

    decider.script = [lose]
    with pytest.raises(LeaseLost):
        _drive(store, host, decider)
    assert store.types() == []


def test_the_fenced_store_reads_through_and_checks_the_lease_before_writes():
    store = Store(Run(), [Step("s1", "model_call")])
    checks: list[int] = []
    fenced = engine._FencedStore(store, lambda: checks.append(1))
    assert fenced.get_run("r") is store.run
    assert fenced.get_steps("r") == store.steps
    assert fenced.get_step("s1") is store.steps[0]
    assert fenced.next_sequence("r") == 1
    assert fenced.drained_events("r", 0) == []
    assert fenced.handler_context == "ctx"
    fenced.rollback()
    assert checks == []
    fenced.set_run_status(store.run, "running")
    fenced.set_step_state("s1", "running")
    fenced.append_event("r", contracts.RUN_RESUMED)
    assert checks == [1, 1, 1]


def test_restoring_loop_state_ignores_malformed_records():
    store, host, decider = _setup([("blocked",)])
    store.steps.append(Step("a1", "model_call", status="completed"))
    for payload in (
        "not an object",
        {"signature": 7, "kind": ACT},
        {"signature": "s", "action_ids": "a1", "action_digests": []},
        {"signature": "s", "action_ids": ["a1"], "action_digests": [3], "unchanged": "x"},
        {"signature": "s", "action_ids": ["a1"], "action_digests": ["d"], "unchanged": 1},
        {"signature": "s", "guidance_applied": True, "unchanged": 0},
    ):
        store.append_event("r", contracts.DECISION_MADE, payload=payload)  # type: ignore[arg-type]
    store.append_event("r", contracts.MANDATE_ASKED, step_id="a1", payload={"mandate_digest": 1})
    drive = engine._ObjectiveDrive(
        store, _registry(), decider, host, contracts.BUILTIN_ACTIONS, None
    )
    drive.preflight(store.run)
    assert drive.decisions == 5
    assert drive.last_signature == "s"
    assert drive.ran == set()  # the last record applied guidance, which resets the stall state
    assert drive.proposed == {"a1": ("s", "d")}
    assert drive.bindings == {}
