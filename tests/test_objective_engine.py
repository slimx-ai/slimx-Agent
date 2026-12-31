"""Objective mode: a decider proposes actions; the engine gates, admits, invokes and stops them."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from slimx_agent import actions, contracts, engine
from slimx_agent.actions import (
    ActionDescriptor,
    ActionProfile,
    EffectLevel,
    Idempotency,
    IncompleteDescriptor,
    ResourceClaims,
    action_digest,
)
from slimx_agent.capabilities.workspace import LIST_FILES
from slimx_agent.mandate import Budgets, Mandate, MandateInvalid, ResourceScope, Verdict
from slimx_agent.objective import (
    ACT,
    BLOCKED,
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
    usage_problem,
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

    names = ("model_call", "write_file", "run_command", "web_search", "mcp_call")
    for name in dict.fromkeys([*names, "apply_patch_sandbox", *handlers]):
        registry.register(name, handlers.get(name, ok))
    return registry


def _drive(store, host, decider, registry=None, ends=None, catalog=None):
    yielded = list(
        engine.execute_run_events(
            store,
            registry or _registry(),
            store.run,
            profile="profile",
            decider=decider,
            host=host,
            on_run_end=(lambda run, status: ends.append(status)) if ends is not None else None,
            catalog=catalog,
        )
    )
    return [payload["type"] for _kind, payload in yielded]


def _setup(script, **host_overrides):
    store = Store(Run())
    host = Host(store, **host_overrides)
    return store, host, Decider(store, script)


WRITE = ("write_file", {"path": "src/app.py", "content": "print(1)"})
LISTING = ("list_files", {"path": ".", "depth": 1})


def test_decide_act_observe_finish_completes_the_run():
    store, host, decider = _setup(
        [("act", [WRITE, ("run_command", {"argv": ["pytest"]})]), ("finish",)]
    )
    ends: list[str] = []
    streamed = _drive(store, host, decider, ends=ends)
    assert store.run.status == "completed" and ends == ["completed"]
    assert [s.status for s in store.steps] == ["completed", "completed"]
    assert store.types() == [
        contracts.DECISION_STARTED,
        contracts.DECISION_MADE,
        contracts.APPROVAL_GRANTED,
        contracts.STEP_STARTED,
        contracts.STEP_COMPLETED,
        contracts.APPROVAL_GRANTED,
        contracts.STEP_STARTED,
        contracts.STEP_COMPLETED,
        contracts.DECISION_STARTED,
        contracts.FINISH_REQUESTED,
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
        (("run_command", {"argv": ["pytest"], "command": "x"}), "invalid_arguments"),
        (("write_file", {"file_path": "tests/t.py"}), "invalid_arguments"),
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
        (("write_file", None), "claims_unestablished"),
        (("run_command", None), "claims_unestablished"),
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


@pytest.mark.parametrize(
    "arguments",
    [
        {"argv": ["pytest"], "cwd": "../../etc"},
        {"argv": ["pytest"], "command": "rm -rf /"},
        {"argv": ["pytest"], "apply": "yes"},
        {"argv": ["pytest"], "sudo": True},
    ],
)
def test_an_approval_never_makes_invalid_arguments_dispatchable(arguments):
    store, host, decider = _setup([("act", [("run_command", arguments)]), ("finish",)])
    _drive(store, host, decider)
    assert store.payloads(contracts.MANDATE_ASKED) == []
    assert store.payloads(contracts.MANDATE_REFUSED)[0]["reason_code"] == "invalid_arguments"
    # A member (or a host bug) marks it approved anyway: it is evaluated again and refused.
    dispatched: list[Any] = []
    store.steps[0].status = "approved"
    store.run.status = "planned"
    _drive(
        store,
        host,
        decider,
        registry=_registry(run_command=lambda c, r, s, p: dispatched.append(s.arguments) or {}),
    )
    assert dispatched == []
    assert store.steps[0].status == "skipped"
    assert [p["reason_code"] for p in store.payloads(contracts.MANDATE_REFUSED)] == [
        "invalid_arguments",
        "invalid_arguments",
    ]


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
    # The default limit is three unchanged signatures in a row; at the limit the decider gets
    # one reflection turn, and the next unchanged signature pauses.
    assert Budgets().no_progress_limit == 3
    assert store.payloads(contracts.NO_PROGRESS) == [{"reason_code": "no_progress", "unchanged": 4}]
    assert store.payloads(contracts.RUN_PAUSED)[-1]["reason_code"] == "no_progress"
    assert [context.reflection for context in decider.contexts] == ["", "", "", "no_progress"]
    assert store.payloads(contracts.DECISION_MADE)[-1]["reflection"] == "no_progress"


def test_guidance_clears_a_no_progress_pause():
    script = [("act", [("model_call", {"n": n})]) for n in range(5)]
    store, host, decider = _setup(script)
    host.frozen_signature = True
    host.mandate_value = _mandate(budgets=Budgets(no_progress_limit=2))
    _drive(store, host, decider)
    assert store.payloads(contracts.RUN_PAUSED)[-1]["reason_code"] == "no_progress"
    host.guidance = [Guidance("g1", "try a different approach")]
    decider.script = [("blocked",)]
    store.run.status = "planned"
    _drive(store, host, decider)
    assert decider.contexts[-1].guidance == (Guidance("g1", "try a different approach"),)
    assert decider.contexts[-1].reflection == ""  # guidance resets the stall state
    assert host.applied == [(["g1"], "d4")]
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
    host.mandate_value = _mandate(budgets=Budgets(no_progress_limit=2))
    _drive(store, host, decider)
    assert store.payloads(contracts.RUN_PAUSED)[-1]["reason_code"] == "decider_blocked"
    store.run.status = "planned"
    decider.script = [("act", [("model_call", {"n": 2})])]
    _drive(store, host, decider)
    # The resumed drive reaches the limit at once: its first decision is the reflection turn,
    # and the next unchanged signature pauses.
    assert store.payloads(contracts.NO_PROGRESS)[-1] == {
        "reason_code": "no_progress",
        "unchanged": 3,
    }
    assert decider.contexts[-1].iteration == 3
    assert decider.contexts[-1].reflection == "no_progress"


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


def _paused_on(store: Store) -> dict[str, Any]:
    return store.payloads(contracts.RUN_PAUSED)[-1]


def test_the_retry_is_once_per_action_across_drives():
    calls = {"n": 0}

    def lost(ctx, run, step, profile):
        calls["n"] += 1
        raise StepOutcomeUnknown("lost")

    store, host, decider = _setup([("act", [("model_call", {})])])
    for _ in range(4):
        store.run.status = "planned"
        _drive(store, host, decider, registry=_registry(model_call=lost))
        assert store.run.status == "paused"
        assert _paused_on(store)["reason_code"] == "outcome_unknown"
    assert host.retried == ["a1"]
    assert store.types().count(contracts.ACTION_RETRIED) == 1
    # The first dispatch and its one retry; later drives never dispatch the running step.
    assert calls["n"] == 2 and store.steps[0].status == "running"


def test_a_retry_that_took_effect_but_failed_to_answer_still_counts():
    calls = {"n": 0}

    def lost(ctx, run, step, profile):
        calls["n"] += 1
        raise StepOutcomeUnknown("lost")

    store, host, decider = _setup([("act", [("model_call", {})])])
    retry = host.retry

    def retry_then_lose_the_answer(run, step):
        retry(run, step)  # the host opened the new generation (the step is pending again) ...
        raise RuntimeError("response lost")  # ... and its answer never arrived

    host.retry = retry_then_lose_the_answer
    _drive(store, host, decider, registry=_registry(model_call=lost))
    assert _paused_on(store)["reason_code"] == "host_error"
    assert store.types().count(contracts.ACTION_RETRIED) == 1
    assert store.steps[0].status == "pending"
    # The next drive dispatches the new generation once; its unknown outcome is not retried again.
    store.run.status = "planned"
    _drive(store, host, decider, registry=_registry(model_call=lost))
    assert _paused_on(store)["reason_code"] == "outcome_unknown"
    assert host.retried == ["a1"] and calls["n"] == 2
    assert store.types().count(contracts.ACTION_RETRIED) == 1


@pytest.mark.parametrize(
    "action", [WRITE, ("run_command", {"argv": ["pytest"], "apply": True})], ids=["keyed", "manual"]
)
def test_a_non_replay_safe_unknown_outcome_pauses_and_is_never_dispatched_again(action):
    calls = {"n": 0}

    def lost(ctx, run, step, profile):
        calls["n"] += 1
        raise StepOutcomeUnknown("lost")

    store, host, decider = _setup([("act", [action]), ("finish",)])
    registry = _registry(**{action[0]: lost})
    _drive(store, host, decider, registry=registry)
    assert store.run.status == "paused" and store.steps[0].status == "running"
    assert _paused_on(store) == {
        **_paused_on(store),
        "reason_code": "outcome_unknown",
        "step_id": "a1",
        "type": action[0],
    }
    assert host.retried == [] and calls["n"] == 1
    # A later drive finds it still running: it pauses again and never re-enters the handler.
    store.run.status = "planned"
    _drive(store, host, decider, registry=registry)
    assert calls["n"] == 1 and store.run.status == "paused"
    # The host resolves it from its records: the run continues.
    store.steps[0].status = "completed"
    store.run.status = "planned"
    _drive(store, host, decider, registry=registry)
    assert store.run.status == "completed" and calls["n"] == 1


def test_an_undeclared_handler_exception_is_an_unknown_outcome_not_a_failure():
    runs = {"n": 0}

    def half_commit(ctx, run, step, profile):
        runs["n"] += 1
        raise RuntimeError("connection reset after commit")

    store, host, decider = _setup([("act", [WRITE]), ("act", [WRITE]), ("finish",)])
    _drive(store, host, decider, registry=_registry(write_file=half_commit))
    assert runs["n"] == 1
    assert store.steps[0].status == "running"
    assert _paused_on(store)["reason_code"] == "outcome_unknown"
    assert contracts.STEP_FAILED not in store.types()
    # Even a store that would let the step be re-entered never sees a second dispatch.
    store.run.status = "planned"
    _drive(store, host, decider, registry=_registry(write_file=half_commit))
    assert runs["n"] == 1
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


# --------------------------------------------------------------------------- failing host seams


def _host_down(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("host down")


def _failing(callback: str):
    """A drive that reaches ``callback`` after it started, with that callback raising."""

    def lost(ctx, run, step, profile):
        raise StepOutcomeUnknown("lost")

    store, host, decider = _setup([("act", [WRITE]), ("finish",)])
    registry = None
    if callback == "mandate":
        reads = {"n": 0}
        mandate = host.mandate

        def flaky_mandate(run):
            reads["n"] += 1
            return _host_down() if reads["n"] > 1 else mandate(run)

        host.mandate = flaky_mandate
    elif callback == "decide":
        decider.decide = _host_down
    elif callback == "guidance":
        host.pending_guidance = _host_down
    elif callback == "guidance_applied":
        host.guidance = [Guidance("g1", "smaller steps")]
        host.guidance_applied = _host_down
    elif callback == "progress":
        host.progress_signature = _host_down
    elif callback == "usage":
        host.mandate_value = _mandate(budgets=Budgets(max_tokens=1000))
        host.usage = _host_down
    elif callback == "finish":
        decider.script = [("finish",)]
        host.verify_finish = _host_down
    elif callback == "admit":
        host.admit = _host_down
    elif callback == "retry":
        decider.script = [("act", [("model_call", {})])]
        registry = _registry(model_call=lost)
        host.retry = _host_down
    elif callback == "resolve_claims":
        decider.script = [("act", [("apply_patch_sandbox", {})])]
        host.resolve_claims = _host_down
    else:
        assert callback == "observe"
        host.observe = _host_down
    return store, host, decider, registry


HOST_CALLBACKS = [
    "mandate",
    "decide",
    "guidance",
    "guidance_applied",
    "progress",
    "usage",
    "finish",
    "admit",
    "retry",
    "resolve_claims",
    "observe",
]


@pytest.mark.parametrize("callback", HOST_CALLBACKS)
def test_every_failing_host_callback_ends_the_drive_with_a_typed_pause(callback):
    store, host, decider, registry = _failing(callback)
    _drive(store, host, decider, registry=registry)
    assert store.run.status == "paused"
    paused = _paused_on(store)
    if callback == "decide":
        assert paused["reason_code"] == "decider_error"
    else:
        assert paused["reason_code"] == "host_error"
        assert paused["callback"] == callback and paused["error"] == "RuntimeError"
    # Only an action whose outcome is unknown stays running (its retry never happened).
    running = [s.id for s in store.steps if s.status == "running"]
    assert running == (["a1"] if callback == "retry" else [])


def test_a_mandate_that_cannot_be_read_as_the_drive_starts_writes_nothing():
    store, host, decider = _setup([("finish",)])
    host.mandate = _host_down
    with pytest.raises(RuntimeError, match="host down"):
        _drive(store, host, decider)
    assert store.run.status == "planned" and store.events == []


class HostWithoutClaims(Host):
    """A host that predates the claims seam."""

    @property
    def resolve_claims(self):  # type: ignore[override]
        raise AttributeError("resolve_claims")


def test_a_host_without_the_claims_seam_makes_an_indirect_write_ask():
    store = Store(Run())
    host = HostWithoutClaims(store)
    decider = Decider(store, [("act", [("apply_patch_sandbox", {})])])
    _drive(store, host, decider)
    assert store.run.status == "awaiting_approval" and host.admitted == []
    assert store.payloads(contracts.MANDATE_ASKED)[0]["reason_code"] == "claims_unestablished"


def test_claims_of_the_wrong_type_are_a_host_error():
    store, host, decider = _setup([("act", [("apply_patch_sandbox", {})])])
    host.resolve_claims = lambda run, step: ["src/a.py"]
    _drive(store, host, decider)
    assert _paused_on(store)["reason_code"] == "host_error"
    assert _paused_on(store)["callback"] == "resolve_claims"


# --------------------------------------------------------------------------- host-resolved claims


class Crash(BaseException):
    """A worker dying mid-action (not an exception the engine handles)."""


def _crash(ctx, run, step, profile):
    raise Crash


PATCH = ("apply_patch_sandbox", {"proposal_step_id": "p1"})


def test_an_admitted_indirect_write_whose_staged_files_change_is_asked_again():
    store, host, decider = _setup([("act", [PATCH]), ("finish",)])
    host.claims["a1"] = ResourceClaims(writes=("src/a.py",))
    with pytest.raises(Crash):
        _drive(store, host, decider, registry=_registry(apply_patch_sandbox=_crash))
    granted = store.payloads(contracts.APPROVAL_GRANTED)[0]
    # The host's durable state after the admission; then the staged files change (for example
    # a replay-safe retry of the proposal under the same id).
    store.steps[0].status = "approved"
    host.claims["a1"] = ResourceClaims(writes=("tests/test_x.py",))
    dispatched: list[str] = []
    store.run.status = "planned"
    _drive(
        store,
        host,
        decider,
        registry=_registry(apply_patch_sandbox=lambda c, r, s, p: dispatched.append(s.id) or {}),
    )
    assert dispatched == []
    asked = store.payloads(contracts.MANDATE_ASKED)[-1]
    assert asked["reason_code"] == "protected_path"
    assert asked["action_digest"] != granted["action_digest"]
    assert store.steps[0].status == "awaiting_approval"


def test_a_member_approval_binds_the_staged_files_it_was_asked_about():
    store, host, decider = _setup([("act", [PATCH]), ("finish",)])
    host.mandate_value = _mandate(auto_level=EffectLevel.L0)
    host.claims["a1"] = ResourceClaims(writes=("src/a.py",))
    _drive(store, host, decider)
    assert store.payloads(contracts.MANDATE_ASKED)[0]["reason_code"] == "above_level"
    dispatched: list[str] = []
    registry = _registry(apply_patch_sandbox=lambda c, r, s, p: dispatched.append(s.id) or {})
    # Approved, then the staged files change before it runs: asked again, never dispatched.
    store.steps[0].status = "approved"
    host.claims["a1"] = ResourceClaims(writes=("tests/test_x.py",))
    store.run.status = "planned"
    _drive(store, host, decider, registry=registry)
    assert dispatched == []
    assert store.payloads(contracts.MANDATE_ASKED)[-1]["reason_code"] == "protected_path"
    # Approved again with the files unchanged since the ask: the member's decision carries it.
    store.steps[0].status = "approved"
    store.run.status = "planned"
    _drive(store, host, decider, registry=registry)
    assert dispatched == ["a1"] and store.run.status == "completed"


# --------------------------------------------------------------------------- host descriptors


def _host_catalog(*descriptors: Any) -> Any:
    return contracts.BUILTIN_ACTIONS.extended(descriptors)


CLOSED = {"type": "object", "additionalProperties": False}


def test_a_derived_host_profile_missing_its_declared_claim_kind_asks():
    def derive(arguments):
        if arguments is None:
            return ActionProfile(EffectLevel.L2, Idempotency.MANUAL, established=False)
        return ActionProfile(EffectLevel.L2, Idempotency.MANUAL, ResourceClaims(), established=True)

    descriptor = ActionDescriptor(
        "host_write",
        "Host write",
        "host",
        actions.WRITE,
        EffectLevel.L2,
        Idempotency.MANUAL,
        derive=derive,
        claim_kinds=frozenset({"writes"}),
        arguments_schema=CLOSED,
    )
    store, host, decider = _setup([("act", [("host_write", {})])])
    registry = _registry()
    registry.register("host_write", lambda c, r, s, p: {})
    _drive(store, host, decider, registry=registry, catalog=_host_catalog(descriptor))
    assert host.admitted == [] and store.run.status == "awaiting_approval"
    assert store.payloads(contracts.MANDATE_ASKED)[0]["reason_code"] == "claims_unestablished"


def test_a_host_descriptor_that_raises_is_refused_and_the_drive_continues():
    def broken(arguments):
        raise ValueError("extractor bug")

    descriptor = ActionDescriptor(
        "host_write",
        "Host write",
        "host",
        actions.WRITE,
        EffectLevel.L2,
        Idempotency.MANUAL,
        claims=broken,
        claim_kinds=frozenset({"writes"}),
        arguments_schema=CLOSED,
    )
    store, host, decider = _setup([("act", [("host_write", {})]), ("finish",)])
    registry = _registry()
    registry.register("host_write", lambda c, r, s, p: {})
    _drive(store, host, decider, registry=registry, catalog=_host_catalog(descriptor))
    assert store.steps[0].status == "skipped"
    assert store.payloads(contracts.MANDATE_REFUSED)[0]["reason_code"] == "descriptor_error"
    assert store.run.status == "completed"
    # A schema keyword value of the wrong type never reaches a drive: it cannot be registered.
    bad = ActionDescriptor(
        "host_read",
        "Host read",
        "host",
        actions.READ,
        EffectLevel.L0,
        Idempotency.REPLAY_SAFE,
        arguments_schema={
            "type": "object",
            "properties": {"p": {"type": "string", "minLength": "x"}},
        },
    )
    with pytest.raises(IncompleteDescriptor, match="minLength"):
        _host_catalog(bad)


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
    assert store.types() == [contracts.DECISION_STARTED]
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
    assert store.types() == [contracts.DECISION_STARTED, contracts.DECISION_MADE]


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


def test_a_step_left_running_is_an_unknown_outcome_the_engine_never_re_dispatches():
    # Replay-safe: one retry through the host (a new generation), then the ordinary gates.
    store, host, decider = _setup([("finish",)])
    store.steps.append(Step("x1", "run_command", status="running", arguments={"argv": ["pytest"]}))
    _drive(store, host, decider)
    assert host.retried == ["x1"] and store.steps[0].status == "completed"
    assert store.payloads(contracts.ACTION_RETRIED)[0]["reason_code"] == "outcome_unknown"
    # After the retry the gates apply again: a grant that is gone refuses it.
    store2, host2, decider2 = _setup([])
    host2.mandate_value = _mandate(grants=frozenset())
    store2.steps.append(Step("x1", "run_command", status="running", arguments={"argv": ["pytest"]}))
    _drive(store2, host2, decider2)
    assert store2.steps[0].status == "skipped"
    assert store2.payloads(contracts.MANDATE_REFUSED)[0]["reason_code"] == "grant_missing"
    # Not replay-safe, already retried, unseen arguments or no descriptor: a typed pause, and
    # the handler is never called.
    for step, retried_before in [
        (Step("x1", "write_file", status="running", arguments={"path": "src/a.py"}), False),
        (Step("x1", "model_call", status="running", arguments={}), True),
        (Step("x1", "model_call", status="running"), False),
        (Step("x1", "teleport", status="running"), False),
    ]:
        store3, host3, decider3 = _setup([])
        store3.steps.append(step)
        if retried_before:
            store3.append_event("r", contracts.ACTION_RETRIED, step_id="x1", payload={})
        touched: list[str] = []

        def touch(ctx, run, current, profile, seen=touched):
            seen.append(current.id)

        _drive(store3, host3, decider3, registry=_registry(write_file=touch, model_call=touch))
        assert touched == [] and host3.retried == []
        assert store3.run.status == "paused" and step.status == "running"
        assert _paused_on(store3)["reason_code"] == "outcome_unknown"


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


def test_a_decider_that_loses_the_lease_leaves_only_the_start():
    store, host, decider = _setup([])

    def lose(context):
        raise LeaseLost("gone")

    decider.script = [lose]
    with pytest.raises(LeaseLost):
        _drive(store, host, decider)
    assert store.types() == [contracts.DECISION_STARTED]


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


# --------------------------------------------------------------------------- exact paths


def test_a_write_to_a_non_canonical_path_is_refused_and_never_dispatched():
    touched: list[str] = []
    store, host, decider = _setup(
        [("act", [("write_file", {"path": " src/secret", "content": "x"})]), ("finish",)]
    )
    host.mandate_value = _mandate(scope=ResourceScope(file_globs=("src/**", "**")))
    _drive(
        store,
        host,
        decider,
        registry=_registry(write_file=lambda c, r, s, p: touched.append(s.id) or {}),
    )
    assert touched == [] and host.admitted == []
    assert store.payloads(contracts.MANDATE_REFUSED)[0]["reason_code"] == "invalid_arguments"
    assert store.steps[0].status == "skipped" and store.run.status == "completed"


def test_host_claims_naming_a_non_canonical_path_are_refused():
    store, host, decider = _setup([("act", [("apply_patch_sandbox", {})]), ("finish",)])
    host.claims["a1"] = ResourceClaims(writes=("src//a.py",))
    _drive(store, host, decider)
    assert host.admitted == []
    assert store.payloads(contracts.MANDATE_REFUSED)[0]["reason_code"] == "invalid_claims"


# --------------------------------------------------------------------------- guidance boundary


def test_guidance_supersedes_an_action_parked_on_an_ask():
    docs = ("write_file", {"path": "docs/x.md"})
    store, host, decider = _setup([("act", [docs]), ("act", [docs])])
    _drive(store, host, decider)
    assert store.steps[0].status == "awaiting_approval"
    host.guidance = [Guidance("g1", "keep it under src")]
    store.run.status = "planned"
    _drive(store, host, decider)
    first, second = store.steps
    assert first.status == "skipped"
    skipped = store.payloads(contracts.STEP_SKIPPED)[0]
    assert skipped["reason_code"] == "superseded_by_guidance"
    assert skipped["superseded_status"] == "awaiting_approval"
    assert decider.contexts[1].guidance[0].id == "g1"
    assert decider.contexts[1].superseded_action_ids == ("a1",)
    assert host.applied == [(["g1"], "d2")]
    # The same action proposed again is a new step: its ask is its own.
    assert second.status == "awaiting_approval"
    asked = [e["agent_step_id"] for e in store.events if e["type"] == contracts.MANDATE_ASKED]
    assert asked == ["a1", "a2"]


def test_guidance_supersedes_an_approved_action_that_has_not_started():
    docs = ("write_file", {"path": "docs/x.md"})
    store, host, decider = _setup([("act", [docs]), ("act", [docs])])
    _drive(store, host, decider)
    store.steps[0].status = "approved"  # the member approved the ask ...
    host.guidance = [Guidance("g1", "not there")]  # ... and then sent guidance
    dispatched: list[str] = []
    registry = _registry(write_file=lambda c, r, s, p: dispatched.append(s.id) or {})
    store.run.status = "planned"
    _drive(store, host, decider, registry=registry)
    assert dispatched == []
    assert store.steps[0].status == "skipped"
    assert store.payloads(contracts.STEP_SKIPPED)[0]["superseded_status"] == "approved"
    assert decider.contexts[1].guidance[0].id == "g1"
    # The approval never carries over to the identical re-proposal: it asks again.
    assert store.steps[1].status == "awaiting_approval" and dispatched == []


def test_guidance_never_supersedes_an_action_that_already_started():
    store, host, decider = _setup(
        [
            ("act", [("write_file", {"path": "src/a.py"}), ("write_file", {"path": "src/b.py"})]),
            ("finish",),
        ]
    )

    def guide_mid_action(ctx, run, step, profile):
        host.guidance = [Guidance("g1", "change course")]
        return {"ok": True}

    _drive(store, host, decider, registry=_registry(write_file=guide_mid_action))
    assert [s.status for s in store.steps] == ["completed", "skipped"]
    assert store.payloads(contracts.STEP_SKIPPED)[0]["superseded_status"] == "pending"
    # A step an earlier drive left running is not superseded either: its outcome is unknown.
    store2, host2, decider2 = _setup([])
    store2.steps.append(Step("x1", "write_file", status="running", arguments={"path": "src/a.py"}))
    store2.steps.append(Step("x2", "write_file", arguments={"path": "src/b.py"}))
    host2.guidance = [Guidance("g1", "stop")]
    _drive(store2, host2, decider2)
    assert [s.status for s in store2.steps] == ["running", "pending"]
    assert _paused_on(store2)["reason_code"] == "outcome_unknown"
    assert host2.applied == [] and contracts.STEP_SKIPPED not in store2.types()


# --------------------------------------------------------------------------- non-act decisions


@pytest.mark.parametrize("kind", [FINISH, BLOCKED])
def test_only_an_act_decision_may_carry_actions(kind):
    with pytest.raises(ValueError, match="only 'act'"):
        Decision(kind, "d1", (Step("a1", "model_call"),))
    assert Decision(kind, "d1").actions == ()


@pytest.mark.parametrize("kind", [FINISH, BLOCKED])
def test_the_engine_refuses_a_non_act_decision_that_carries_actions(kind):
    store, host, decider = _setup([])

    def smuggle(context):
        step = Step("a1", "model_call", arguments={})
        store.steps.append(step)
        decision = Decision(ACT, "d1", (step,))
        object.__setattr__(decision, "kind", kind)  # a decider that bypassed the type's check
        return decision

    decider.script = [smuggle]
    _drive(store, host, decider)
    assert _paused_on(store)["reason_code"] == "decider_failed"
    assert contracts.DECISION_MADE not in store.types()
    assert host.finish_calls == 0 and store.steps[0].status == "pending"


def test_an_accepted_finish_never_completes_over_actions_that_have_not_run():
    store, host, decider = _setup([])

    def finish_with_a_leftover(context):
        store.steps.append(Step("a9", "model_call", arguments={}))  # persisted, never proposed
        return Decision(FINISH, "d1")

    decider.script = [finish_with_a_leftover]
    ends: list[str] = []
    _drive(store, host, decider, ends=ends)
    assert store.run.status == "paused" and ends == []
    paused = _paused_on(store)
    assert paused["reason_code"] == "open_actions" and paused["action_ids"] == ["a9"]
    assert contracts.RUN_COMPLETED not in store.types()
    assert store.steps[0].status == "pending"


# --------------------------------------------------------------------------- superseded actions


def test_a_superseded_ask_is_never_dispatched_whatever_status_a_host_writes_later():
    docs = ("write_file", {"path": "docs/x.md"})
    store, host, decider = _setup([("act", [docs])])
    _drive(store, host, decider)
    asked = store.payloads(contracts.MANDATE_ASKED)[0]
    dispatched: list[str] = []
    registry = _registry(write_file=lambda c, r, s, p: dispatched.append(s.id) or {})
    host.guidance = [Guidance("g1", "not under docs")]

    def stale_approval_then_act(context):
        store.steps[0].status = "approved"  # a stale approve click the host accepted
        step = Step("a2", "model_call", arguments={})
        store.steps.append(step)
        return Decision(ACT, "d2", (step,))

    decider.script = [stale_approval_then_act]
    store.run.status = "planned"
    _drive(store, host, decider, registry=registry)
    # In the same drive: refused with a clear reason, never dispatched.
    assert dispatched == [] and store.steps[0].status == "skipped"
    assert store.payloads(contracts.MANDATE_REFUSED) == [
        {"type": "write_file", "reason_code": "superseded"}
    ]
    # On resume the restored state has dropped the binding and still refuses it.
    store.steps[0].status = "approved"
    restored = engine._ObjectiveDrive(
        store, _registry(), decider, host, contracts.BUILTIN_ACTIONS, None
    )
    restored.preflight(store.run)
    assert "a1" in restored.closed and "a1" not in restored.bindings
    assert host.mandate_value.effective("auto_complete").digest() == asked["mandate_digest"]
    store.run.status = "planned"
    _drive(store, host, decider, registry=registry)
    assert dispatched == [] and store.steps[0].status == "skipped"
    assert [p["reason_code"] for p in store.payloads(contracts.MANDATE_REFUSED)] == [
        "superseded",
        "superseded",
    ]


def test_a_superseded_action_records_whether_it_had_prepared_an_effect():
    def prepare_for_review(ctx, run, step, profile):
        step.status = "awaiting_approval"
        raise StepActionPrepared("prepared for review")

    store, host, decider = _setup([("act", [WRITE])])
    _drive(store, host, decider, registry=_registry(write_file=prepare_for_review))
    assert store.steps[0].status == "awaiting_approval"
    committed: list[str] = []
    host.guidance = [Guidance("g1", "drop it")]
    store.run.status = "planned"
    _drive(
        store,
        host,
        decider,
        registry=_registry(write_file=lambda c, r, s, p: committed.append(s.id) or {}),
    )
    assert committed == []  # the commit stage never runs
    skipped = store.payloads(contracts.STEP_SKIPPED)[0]
    assert skipped["reason_code"] == "superseded_by_guidance"
    assert skipped["prepared"] is True and skipped["superseded_status"] == "awaiting_approval"
    assert "discards the prepared generation" in skipped["reason"]
    # In the same drive: a generation re-parked as approved, then guidance before its commit.
    store2, host2, decider2 = _setup([("act", [WRITE])])

    def prepare_then_guide(ctx, run, step, profile):
        step.status = "approved"
        host2.guidance = [Guidance("g2", "stop")]
        raise StepActionPrepared("prepared")

    _drive(store2, host2, decider2, registry=_registry(write_file=prepare_then_guide))
    skipped2 = store2.payloads(contracts.STEP_SKIPPED)[0]
    assert skipped2["prepared"] is True and skipped2["superseded_status"] == "approved"
    # A retried replay-safe action that is superseded had prepared nothing.
    store3, host3, decider3 = _setup([])
    store3.steps.append(Step("x1", "model_call", status="running", arguments={}))
    store3.append_event("r", contracts.STEP_STARTED, step_id="x1", payload={"type": "model_call"})
    original_retry = host3.retry

    def retry_and_guide(run, step):
        host3.guidance = [Guidance("g3", "stop")]
        return original_retry(run, step)

    host3.retry = retry_and_guide
    _drive(store3, host3, decider3)
    skipped3 = store3.payloads(contracts.STEP_SKIPPED)[0]
    assert skipped3["prepared"] is False and skipped3["superseded_status"] == "pending"


def test_prepared_is_null_when_the_host_resolved_an_unknown_outcome():
    def lost(ctx, run, step, profile):
        raise StepOutcomeUnknown("lost")

    store, host, decider = _setup([("act", [WRITE])])
    _drive(store, host, decider, registry=_registry(write_file=lost))
    assert _paused_on(store)["reason_code"] == "outcome_unknown"
    store.steps[0].status = "pending"  # the host resolves it from its own records
    host.guidance = [Guidance("g1", "change of plan")]
    store.run.status = "planned"
    _drive(store, host, decider)
    skipped = store.payloads(contracts.STEP_SKIPPED)[0]
    assert skipped["prepared"] is None
    assert "not in the log" in skipped["reason"]
    # A step that never started is false, a re-parked prepared one true (tested above).
    store2, host2, decider2 = _setup([])
    store2.steps.append(Step("x1", "write_file", arguments={"path": "src/a.py"}))
    store2.append_event("r", contracts.STEP_STARTED, step_id="x1", payload={"type": "write_file"})
    store2.append_event("r", contracts.STEP_COMPLETED, step_id="x1", payload={})
    host2.guidance = [Guidance("g2", "stop")]
    _drive(store2, host2, decider2)
    assert store2.payloads(contracts.STEP_SKIPPED)[0]["prepared"] is False


# --------------------------------------------------------------------------- usage reports

BAD_USAGE = [
    (-1, None),
    (None, -0.5),
    (3, -1),
    (True, None),
    (None, False),
    (1.5, None),
    ("5", None),
    (None, "1"),
    (None, float("nan")),
    (None, float("inf")),
    (None, float("-inf")),
    (None, 10**400),
    (None, -(10**400)),
    (2**63, None),
]


@pytest.mark.parametrize(("tokens", "cost"), BAD_USAGE)
def test_usage_is_a_non_negative_total_or_nothing(tokens, cost):
    assert usage_problem(tokens, cost) is not None
    with pytest.raises(ValueError, match="usage"):
        Usage(tokens=tokens, cost=cost)


def test_usage_accepts_zero_and_holds_cost_as_a_float():
    assert Usage(tokens=0, cost=0) == Usage(0, 0.0)
    assert isinstance(Usage(cost=2).cost, float)
    assert usage_problem(None, None) is None
    # Large but representable: an exact token total up to 2**63 - 1, an integer cost a float holds.
    assert Usage(tokens=2**63 - 1, cost=10**300) == Usage(2**63 - 1, 1e300)


def test_large_representable_usage_still_pauses_at_its_budget():
    store, host, decider = _setup([("finish",)])
    host.mandate_value = _mandate(budgets=Budgets(max_cost=1.0))
    host.usage_value = Usage(cost=10**300)
    _drive(store, host, decider)
    assert _paused_on(store)["limit"] == "cost"


@pytest.mark.parametrize("cost", [10**400, -(10**400)])
def test_an_oversized_budget_cost_is_an_invalid_mandate_not_an_overflow(cost):
    with pytest.raises(MandateInvalid, match="max_cost"):
        Budgets(max_cost=cost)
    assert Budgets(max_cost=10**300).max_cost == 1e300


def test_an_oversized_schema_bound_is_refused_at_registration_not_an_overflow():
    bounded = {
        "type": "object",
        "properties": {"n": {"type": "integer", "maximum": 10**400}},
        "additionalProperties": False,
    }
    with pytest.raises(IncompleteDescriptor, match="maximum"):
        _host_catalog(
            ActionDescriptor(
                "host_read",
                "Host read",
                "host",
                actions.READ,
                EffectLevel.L0,
                Idempotency.REPLAY_SAFE,
                arguments_schema=bounded,
            )
        )
    assert actions.finite_number(10**400) is None and actions.finite_number(-(10**400)) is None
    assert actions.finite_number(10**300) == 1e300 and actions.finite_number(True) is None


@pytest.mark.parametrize(
    "report",
    [
        "altered",
        "altered_oversized",
        "duck_typed",
        "constructed_in_the_seam",
        "oversized_cost",
        "oversized_negative_cost",
    ],
)
def test_a_bad_in_process_usage_report_pauses_with_a_host_error(report):
    store, host, decider = _setup([("finish",)])
    host.mandate_value = _mandate(budgets=Budgets(max_tokens=100, max_cost=1.0))
    if report.startswith("altered"):
        usage = Usage(tokens=1)
        # A host that bypassed the type's check.
        if report == "altered":
            object.__setattr__(usage, "tokens", -5)
        else:
            object.__setattr__(usage, "cost", 10**400)
        host.usage_value = usage
    elif report == "duck_typed":
        host.usage_value = SimpleNamespace(tokens=-5, cost=None)  # type: ignore[assignment]
    elif report == "constructed_in_the_seam":
        host.usage = lambda run: Usage(cost=-1.0)
    elif report == "oversized_cost":
        host.usage = lambda run: Usage(cost=10**400)
    else:
        host.usage = lambda run: Usage(cost=-(10**400))
    _drive(store, host, decider)
    paused = _paused_on(store)
    assert paused["reason_code"] == "host_error" and paused["callback"] == "usage"
    assert store.run.status == "paused" and host.finish_calls == 0


def test_honest_usage_still_pauses_at_the_budget_and_zero_does_not():
    store, host, decider = _setup([("finish",)])
    host.mandate_value = _mandate(budgets=Budgets(max_tokens=100))
    host.usage_value = Usage(tokens=100)
    _drive(store, host, decider)
    assert _paused_on(store)["limit"] == "tokens"
    store2, host2, decider2 = _setup([("finish",)])
    host2.mandate_value = _mandate(budgets=Budgets(max_tokens=100, max_cost=1.0))
    host2.usage_value = Usage(tokens=0, cost=0.0)
    _drive(store2, host2, decider2)
    assert store2.run.status == "completed"


@pytest.mark.parametrize("reply", ["failure", "bug", "blocked", "finish"])
def test_cancellation_during_a_decision_never_resurrects_or_finishes_the_run(reply):
    store, host, decider = _setup([])

    def cancel(_context):
        store.run.status = "cancelled"
        if reply == "failure":
            raise DecisionFailed("cancelled provider")
        if reply == "bug":
            raise RuntimeError("late failure")
        return Decision(reply, "late")

    decider.script = [cancel]
    _drive(store, host, decider)
    assert store.run.status == "cancelled"
    assert contracts.RUN_PAUSED not in store.types()
    assert contracts.RUN_COMPLETED not in store.types()
    assert len(decider.contexts) == 1
    assert store.steps == []


@pytest.mark.parametrize("action", [WRITE, ("model_call", {}), LISTING])
@pytest.mark.parametrize("fixed", [False, True])
def test_interrupted_repeat_is_closed_before_dispatch(tmp_path, action, fixed):
    from slimx_agent.reference import JsonlRunStore

    journal = tmp_path / "journal"
    store = JsonlRunStore(journal)
    store.create_run("r", allowed_tools_json=ALL_GRANTS)
    rejected, entries, reflections = [], [], []

    class Strategy:
        def decide(self, run, context):
            key = f"d{context.iteration}"
            reflections.append(context.reflection)
            if rejected:
                return Decision(FINISH, key)
            step = store.add_step(run.id, *action, decision_id=key)
            return Decision(ACT, key, (step,))

    class Progress(Host):
        def progress_signature(self, run):
            return ProgressSignature("fixed", frozenset(), "work") if fixed else None

        def world_fingerprint(self, run):
            return "A"

    def handle(ctx, run, step, profile):
        entries.append(step.id)
        return {"entries": 0} if step.type == "list_files" else {}

    def drive():
        list(
            engine.execute_run_events(
                store,
                _registry(**{action[0]: handle}),
                store.runs()[0],
                profile=None,
                decider=Strategy(),
                host=Progress(store),
                catalog=_host_catalog(LIST_FILES),
            )
        )

    append = store.append_event

    def interrupt(*args, **kwargs):
        event = append(*args, **kwargs)
        if event["type"] == contracts.DECISION_MADE and event["payload_json"].get("repeated"):
            rejected.extend(event["payload_json"]["action_ids"])
            raise LeaseLost()
        return event

    store.append_event = interrupt
    with pytest.raises(LeaseLost):
        drive()
    store = JsonlRunStore(journal)
    drive()
    assert store.runs()[0].status == "completed"
    assert rejected and set(entries).isdisjoint(rejected)
    assert store.get_step(rejected[0]).status == "skipped"
    assert reflections.count("repeated_action") == 1 and reflections[-1] == "repeated_action"
    if action == LISTING:
        assert len(entries) == 1


class Folder:
    """An empty workspace a test can change, and every listing that was actually dispatched."""

    def __init__(self, script, *, fixed):
        self.store, self.host, self.decider = _setup(script)
        self.world: str | None = "A"
        self.calls: list[tuple[int, int]] = []
        self.after_read = lambda: None
        self.host.frozen_signature = fixed
        if not fixed:
            self.host.progress_signature = lambda run: None
        self.host.world_fingerprint = lambda run: self.world
        self.host.observation_text = lambda run, step: str((step.output_refs or {}).get("entries"))

    def drive(self, **handlers):
        def listing(ctx, run, step, profile):
            entries = int(self.world not in ("A", None))
            self.calls.append((step.arguments["depth"], entries))
            self.after_read()
            return {"entries": entries, "observation": step.id}

        _drive(
            self.store,
            self.host,
            self.decider,
            _registry(list_files=listing, **handlers),
            catalog=_host_catalog(LIST_FILES),
        )


def _listing(depth=1, path="."):
    return ("list_files", {"path": path, "depth": depth})


@pytest.mark.parametrize("fixed", [False, True])
def test_an_empty_listing_is_not_repeated_while_the_workspace_holds_still(fixed):
    folder = Folder([("act", [_listing(d)]) for d in (2, 1, 1, 1)], fixed=fixed)
    folder.drive()
    assert [depth for depth, _ in folder.calls] == [2, 1]
    assert [c.reflection for c in folder.decider.contexts] == ["", "", "", "repeated_action"]
    assert _paused_on(folder.store)["reason_code"] == "repeated_action"


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("arrives", ["during the read", "before the next decision"])
def test_a_file_that_arrives_around_an_empty_listing_is_found(fixed, arrives):
    folder = Folder([], fixed=fixed)

    def change():
        folder.world = "B"

    def second(context):
        folder.decider.script.insert(0, ("act", [_listing()]))
        if arrives == "before the next decision":
            change()
        return folder.decider.decide(None, context)

    if arrives == "during the read":
        folder.after_read = change
    folder.decider.script = [("act", [_listing()]), second, ("blocked",)]
    folder.drive()
    assert folder.calls == [(1, 0), (1, 1)]


@pytest.mark.parametrize("fixed", [False, True])
def test_a_listing_overtaken_by_a_change_can_run_again_after_a_resume(fixed):
    folder = Folder([("act", [_listing()]), ("act", [WRITE])], fixed=fixed)
    folder.after_read = lambda: setattr(folder, "world", "B")
    folder.host.mandate_value = _mandate(budgets=Budgets(max_decisions=2))
    folder.drive()
    assert _paused_on(folder.store)["reason_code"] == "budget_exhausted"
    folder.host.mandate_value = _mandate()
    folder.decider.script = [("act", [_listing()])]
    folder.drive()
    assert folder.calls == [(1, 0), (1, 1)]


@pytest.mark.parametrize("fixed", [False, True])
def test_a_new_drive_may_list_once_more_and_then_holds_again(fixed):
    folder = Folder([("act", [_listing(2)]), ("act", [_listing()])], fixed=fixed)
    folder.host.mandate_value = _mandate(budgets=Budgets(max_decisions=2))
    folder.drive()
    assert _paused_on(folder.store)["reason_code"] == "budget_exhausted"
    folder.host.mandate_value = _mandate()
    folder.decider.script = [("act", [_listing()]), ("act", [_listing()]), ("blocked",)]
    folder.drive()
    assert [depth for depth, _ in folder.calls] == [2, 1, 1]
    assert folder.store.steps[-1].status == "skipped"


@pytest.mark.parametrize("other", [_listing(2), _listing(path="src")])
def test_another_depth_or_path_is_a_new_listing(other):
    folder = Folder([("act", [_listing()]), ("act", [other]), ("blocked",)], fixed=True)
    folder.drive()
    assert len(folder.calls) == 2


@pytest.mark.parametrize("missing", ["before", "after", "at the decision", "always"])
def test_a_missing_fingerprint_keeps_the_outcome_rule(missing):
    folder = Folder([("act", [_listing()])] * 3, fixed=False)

    def world(run):
        decisions = len(folder.decider.contexts)
        gone = {
            "before": decisions <= 1 and not folder.calls,
            "after": len(folder.calls) == 1 and decisions == 1,
            "at the decision": decisions == 2 and len(folder.calls) == 1,
            "always": True,
        }[missing]
        return None if gone else "A"

    folder.host.world_fingerprint = world
    folder.drive()
    assert len(folder.calls) == 2  # as without the seam: the derived signature moved once


@pytest.mark.parametrize("fixed", [False, True])
def test_guidance_lets_an_empty_listing_run_again(fixed):
    folder = Folder([("act", [_listing()])] * 3 + [("blocked",)], fixed=fixed)
    folder.after_read = lambda: folder.host.guidance.extend(
        [Guidance("g1", "look again")] if len(folder.calls) == 1 else []
    )
    folder.drive()
    assert len(folder.calls) == 2
    assert folder.decider.contexts[-1].reflection == "repeated_action"


@pytest.mark.parametrize("fixed", [False, True])
def test_guidance_still_frees_the_listing_when_the_drive_is_cut_after_it(fixed):
    folder = Folder([("act", [_listing()]), ("act", [WRITE])], fixed=fixed)
    folder.after_read = lambda: folder.host.guidance.append(Guidance("g1", "write, then look"))

    def cut(ctx, run, step, profile):
        raise LeaseLost()

    with pytest.raises(LeaseLost):
        folder.drive(write_file=cut)
    folder.after_read = lambda: None
    folder.store.steps[-1].status = "completed"  # the host resolved the interrupted write
    folder.decider.script = [("act", [_listing()]), ("blocked",)]
    folder.drive()
    assert len(folder.calls) == 2


@pytest.mark.parametrize("fixed", [False, True])
def test_a_batch_with_a_new_action_beside_a_known_listing_keeps_it(fixed):
    folder = Folder(
        [("act", [_listing()]), ("act", [_listing(), WRITE]), ("blocked",)], fixed=fixed
    )
    folder.drive()
    assert folder.store.steps[-1].type == "write_file"
    assert folder.store.steps[-1].status == "completed"
    assert all(not c.reflection for c in folder.decider.contexts)


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("seen", ["by a decision", "by an action"])
def test_a_change_that_was_undone_still_ends_the_hold(fixed, seen):
    folder = Folder([("act", [_listing()]), ("act", [WRITE]), ("act", [WRITE])], fixed=fixed)
    folder.decider.script[2] = ("act", [("run_command", {"argv": ["pytest"]})])
    folder.decider.script += [("act", [_listing()]), ("blocked",)]
    worlds = iter("BA")

    def move(*_args):
        folder.world = next(worlds)
        return {"ref": folder.world}

    if seen == "by an action":
        folder.drive(write_file=move, run_command=move)
    else:
        play = folder.decider.decide
        folder.decider.decide = lambda run, context: (
            move() if context.iteration in (2, 3) else None,
            play(run, context),
        )[1]
        folder.drive()
    assert folder.calls == [(1, 0), (1, 0)]


@pytest.mark.parametrize("cut", [False, True])
def test_a_later_listing_with_entries_replaces_the_empty_one_on_resume(cut):
    folder = Folder([("act", [_listing()]), ("act", [_listing()])], fixed=True)
    folder.after_read = lambda: setattr(folder, "world", "B")
    observe = folder.host.observe

    def lose(run, step, observation):
        observe(run, step, observation)
        if cut and len(folder.calls) == 2:
            raise LeaseLost()

    folder.host.observe = lose
    if cut:
        with pytest.raises(LeaseLost):
            folder.drive()
        folder.host.observe = observe
    folder.decider.script += [("act", [_listing()]), ("blocked",)]
    folder.drive()
    assert folder.calls == [(1, 0), (1, 1)]
    assert folder.store.steps[-1].status == "skipped"


@pytest.mark.parametrize("fixed", [False, True])
def test_a_write_that_changes_the_workspace_allows_a_fresh_listing(fixed):
    folder = Folder([("act", [_listing()]), ("act", [WRITE]), ("act", [_listing()])], fixed=fixed)

    def write(ctx, run, step, profile):
        folder.world = "B"
        return {"path": "src/app.py"}

    folder.drive(write_file=write)
    assert folder.calls == [(1, 0), (1, 1)]


def test_a_new_action_beside_a_known_listing_still_needs_its_grant():
    search = ("web_search", {"query": "x"})
    folder = Folder([("act", [_listing()]), ("act", [_listing(), search])], fixed=True)
    folder.store.run.allowed_tools_json = []
    folder.drive()
    assert folder.store.steps[-1].status == "skipped"
    assert folder.store.payloads(contracts.MANDATE_REFUSED)[0]["type"] == "web_search"


@pytest.mark.parametrize("cut", [contracts.DECISION_MADE, contracts.GUIDANCE_APPLIED])
def test_recover_guidance_once_and_recheck_grants_before_dispatch(cut):
    command = ("run_command", {"argv": ["pytest"]})
    store, host, decider = _setup([("act", [command]), ("finish",)])
    host.guidance = [Guidance("g1", "check")]
    append = store.append_event

    def interrupt(run_id, type, **kwargs):
        if type == contracts.GUIDANCE_APPLIED and cut == type:
            raise LeaseLost()
        event = append(run_id, type, **kwargs)
        if type == cut:
            raise LeaseLost()
        return event

    store.append_event = interrupt
    with pytest.raises(LeaseLost):
        _drive(store, host, decider)
    store.append_event = append
    store.run.allowed_tools_json = []
    _drive(store, host, decider)
    assert host.applied == [(["g1"], "d1")]
    assert not host.admitted and store.steps[0].status == "skipped"
    assert store.payloads(contracts.MANDATE_REFUSED)[0]["reason_code"] == "grant_missing"
    assert len(store.payloads(contracts.GUIDANCE_APPLIED)) == 1


def test_partial_or_mismatched_batch_is_never_published():
    store, host, decider = _setup([])

    def partial(context):
        store.steps.extend([Step("a", "model_call"), Step("b", "model_call")])
        return Decision(ACT, "d1", (store.steps[0],))

    decider.script = [partial, ("finish",)]
    _drive(store, host, decider)
    assert _paused_on(store)["reason_code"] == "unpersisted_actions"
    store.run.status = "planned"
    _drive(store, host, decider)
    assert not host.admitted and [s.status for s in store.steps] == ["skipped", "skipped"]
    assert decider.contexts[-1].iteration == 2


@pytest.mark.parametrize("signature", [{"signature": "same"}, {}])
def test_legacy_repeat_reconciles_but_an_unattributed_proposal_stays_held(signature):
    store, host, decider = _setup([("finish",)])
    store.steps.extend(
        [Step("legacy", "model_call"), Step("repeat", "model_call"), Step("orphan", "model_call")]
    )
    store.append_event(
        "r", contracts.STEP_SKIPPED, step_id="legacy", payload={"reason": "old skip"}
    )
    store.append_event(
        "r",
        contracts.DECISION_MADE,
        payload={
            "decision_id": "old",
            "kind": ACT,
            "action_ids": ["repeat"],
            "repeated": True,
            **signature,
            "action_digests": [action_digest("model_call", {})],
        },
    )
    store.append_event("r", contracts.RUN_PAUSED, payload={"reason_code": "decision_unobserved"})
    _drive(store, host, decider)
    assert [s.status for s in store.steps] == ["skipped", "skipped", "pending"]
    assert contracts.MANDATE_REFUSED not in store.types()
    assert _paused_on(store)["reason_code"] == "decision_unobserved"
    assert not host.admitted and not decider.contexts


def test_a_large_guidance_queue_drains_before_finish():
    store, host, decider = _setup([("finish",), ("finish",)])
    host.guidance = [Guidance(str(i), "note") for i in range(65)]
    _drive(store, host, decider)
    assert store.run.status == "completed" and not host.guidance
    assert [len(c.guidance) for c in decider.contexts] == [64, 1]
    assert host.finish_calls == 1


def test_unpublished_actions_never_swallow_host_checks_or_create_false_refusals():
    store, host, decider = _setup([])

    def interrupt(context):
        store.steps.append(Step("orphan", "model_call"))
        raise LeaseLost()

    decider.script = [interrupt, ("finish",)]
    with pytest.raises(LeaseLost):
        _drive(store, host, decider)
    check = Step("check", "model_call")
    check.origin = "host"
    store.steps.append(check)
    append = store.append_event

    def after_skip(*args, **kwargs):
        event = append(*args, **kwargs)
        if event["type"] == contracts.STEP_SKIPPED:
            raise LeaseLost()
        return event

    store.append_event = after_skip
    with pytest.raises(LeaseLost):
        _drive(store, host, decider)
    store.append_event = append
    _drive(store, host, decider)
    assert [s.status for s in store.steps] == ["skipped", "completed"]
    assert store.types().count(contracts.STEP_SKIPPED) == 1
    assert contracts.MANDATE_REFUSED not in store.types()


@pytest.mark.parametrize("count", [64, 65])
def test_complete_batch_membership_is_independent_of_guidance_page_size(count):
    actions = [("model_call", {"n": i}) for i in range(count)]
    store, host, decider = _setup([("act", actions), ("finish",)])
    host.mandate_value = _mandate(budgets=Budgets(max_actions=count + 1))
    _drive(store, host, decider)
    assert store.run.status == "completed"
    assert len(host.admitted) == count
    published = store.payloads(contracts.DECISION_MADE)[0]
    assert published["action_ids"] == [str(s.id) for s in store.steps]
    assert len(published["action_digests"]) == count


@pytest.mark.parametrize("order", [(1, 0), (0, 0), (0,)])
def test_incomplete_or_reordered_batch_has_no_effects(order):
    store, host, decider = _setup([])

    def wrong(context):
        store.steps.extend([Step("a", "model_call"), Step("b", "model_call")])
        return Decision(ACT, "d1", tuple(store.steps[i] for i in order))

    decider.script = [wrong]
    _drive(store, host, decider)
    assert _paused_on(store)["reason_code"] == "unpersisted_actions"
    assert not host.admitted and not store.payloads(contracts.DECISION_MADE)


def _with_prerequisite(store, *, strip=False, gated=False):
    def propose(context):
        rows = [
            Step(key, "write_file", arguments={"path": f"src/{key}", "content": key})
            for key in ["evidence", "report", "other"]
        ]
        if gated:
            rows[0] = Step("evidence", "run_command", arguments={"argv": ["pytest"]})
        for row, required in zip(rows, [[], ["evidence"], []], strict=True):
            row.requires_v1 = required if not strip else []
        store.steps.extend(rows)
        return Decision(ACT, "d1", tuple(rows), dependencies_v1=((), ("evidence",), ()))

    return propose


@pytest.mark.parametrize(
    "outcome", ["failed", "success", "changed", "unknown", "stripped", "crash"]
)
def test_requirement_survives_failure_replay_and_prior_approval(outcome):
    store, host, decider = _setup([])
    host.prerequisite_version = lambda run, producer: None if outcome == "changed" else "v1"
    decider.script = [_with_prerequisite(store, strip=outcome == "stripped"), ("finish",)]
    calls = []

    def write(ctx, run, step, profile):
        calls.append(step.id)
        if step.id == "evidence":
            if outcome in ("failed", "crash"):
                raise StepExecutionError("could not write")
            if outcome == "unknown":
                raise StepOutcomeUnknown("lost receipt")
        return {"version": "v1"}

    registry = _registry(write_file=write)
    if outcome == "crash":
        settle = store.set_step_state

        def lose_after_skip(key, status, **kwargs):
            if key == "report" and status == "skipped":
                raise LeaseLost()
            return settle(key, status, **kwargs)

        store.set_step_state = lose_after_skip
        with pytest.raises(LeaseLost):
            _drive(store, host, decider, registry)
        store.set_step_state = settle
        store.get_step("report").status = "approved"
    _drive(store, host, decider, registry)
    if outcome == "stripped":
        assert not calls and store.run.status == "paused"
    elif outcome == "unknown":
        assert calls == ["evidence"] and store.run.status == "paused"
    elif outcome == "success":
        assert calls == ["evidence", "report", "other"]
    else:
        assert calls == ["evidence", "other"]
        assert store.get_step("report").status == "skipped"
        assert store.types().count(contracts.STEP_SKIPPED) == 1
        assert contracts.MANDATE_REFUSED not in store.types()
        assert store.payloads(contracts.STEP_SKIPPED)[0]["reason_code"] == "prerequisite_unmet"
        assert decider.contexts[-1].observations[1].reason_code == "prerequisite_unmet"


@pytest.mark.parametrize(
    "cut", ["strip_row", "strip_event", "revoke", "change_at_admit", "refused"]
)
def test_changed_proof_never_authorizes_a_consumer(cut):
    store, host, decider = _setup([])
    host.prerequisite_version = lambda run, producer: "v1"
    decider.script = [_with_prerequisite(store, gated=True), ("finish",)]
    calls = []

    def write(ctx, run, step, profile):
        calls.append(step.id)
        return {"version": "v1"}

    registry = _registry(write_file=write, run_command=write)
    if cut == "refused":
        store.run.allowed_tools_json = []
    if cut == "change_at_admit":
        versions = iter(["v1", "v2"])
        host.prerequisite_version = lambda run, producer: next(versions)
    else:
        original = store.append_event

        def cut_after_publish(run_id, kind, **kw):
            event = original(run_id, kind, **kw)
            if kind == contracts.DECISION_MADE:
                raise LeaseLost()
            return event

        store.append_event = cut_after_publish
        with pytest.raises(LeaseLost):
            _drive(store, host, decider, registry)
        store.append_event = original
        if cut == "strip_row":
            store.steps[1].requires_v1 = []
        if cut == "strip_event":
            store.payloads(contracts.DECISION_MADE)[0]["dependencies_v1"] = [[], [], []]
        if cut == "revoke":
            store.run.allowed_tools_json = []
    _drive(store, host, decider, registry)
    if cut == "change_at_admit":
        assert calls == ["evidence", "other"]
    elif cut.startswith("strip"):
        assert not calls and store.run.status == "paused"
    else:
        assert calls == ["other"]
        assert store.steps[0].status == store.steps[1].status == "skipped"
        assert store.payloads(contracts.STEP_SKIPPED)[-1]["reason_code"] == "prerequisite_unmet"


@pytest.mark.parametrize("change", ["grant", "requires"])
def test_a_dependency_is_rechecked_after_the_producer_settles(change):
    store, host, decider = _setup([])
    host.prerequisite_version = lambda run, producer: "v1"
    decider.script = [_with_prerequisite(store, gated=True), ("finish",)]
    calls = []

    def produce(ctx, run, step, profile):
        if change == "grant":
            run.allowed_tools_json = []
        else:
            store.steps[1].requires_v1 = []
        calls.append(step.id)
        return {"version": "v1"}

    def consume(ctx, run, step, profile):
        calls.append(step.id)

    _drive(store, host, decider, _registry(run_command=produce, write_file=consume))
    if change == "grant":
        assert calls == ["evidence", "other"] and store.steps[1].status == "skipped"
    else:
        assert calls == ["evidence"] and store.run.status == "paused"


def _cut_after_publication(store, host, decider):
    append = store.append_event

    def cut(run_id, kind, **kwargs):
        event = append(run_id, kind, **kwargs)
        if kind == contracts.DECISION_MADE:
            raise LeaseLost()
        return event

    store.append_event = cut
    with pytest.raises(LeaseLost):
        _drive(store, host, decider)
    store.append_event = append
    assert not host.admitted
    return store.payloads(contracts.DECISION_MADE)[0]


@pytest.mark.parametrize(
    "cut",
    [
        "none",
        "missing_middle",
        "missing_all",
        "swapped",
        "duplicate_row",
        "extra_row",
        "short_digests",
        "long_digests",
        "wrong_digest",
        "non_string_digest",
        "duplicate_id",
        "unhashable_id",
        "short_types",
        "wrong_type",
        "lost_signature",
        "wrong_edge",
        "lost_edge",
        "changed_last",
        "short_ids",
    ],
)
def test_interrupted_publication_must_match_the_whole_persisted_batch(cut):
    store, host, decider = _setup([])
    host.prerequisite_version = lambda run, producer: "v1"
    decider.script = [_with_prerequisite(store), ("finish",)]
    payload = _cut_after_publication(store, host, decider)
    if cut == "missing_middle":
        store.steps.pop(1)
    if cut == "missing_all":
        store.steps.clear()
    if cut == "swapped":
        store.steps[:2] = reversed(store.steps[:2])
    if cut == "duplicate_row":
        store.steps.insert(1, store.steps[0])
    if cut == "extra_row":
        store.steps.append(Step("extra", "model_call"))
    if cut == "short_digests":
        payload["action_digests"].pop()
    if cut == "long_digests":
        payload["action_digests"].append("extra")
    if cut == "wrong_digest":
        payload["action_digests"][2] = "changed"
    if cut == "non_string_digest":
        payload["action_digests"][2] = None
    if cut == "duplicate_id":
        payload["action_ids"][2] = "report"
    if cut == "unhashable_id":
        payload["action_ids"][2] = []
    if cut == "short_types":
        payload["action_types"].pop()
    if cut == "wrong_type":
        payload["action_types"][2] = "read_file"
    if cut == "lost_signature":
        del payload["signature"]
    if cut == "wrong_edge":
        payload["dependencies_v1"][2] = ["evidence"]
    if cut == "lost_edge":
        store.steps[1].requires_v1 = []
    if cut == "changed_last":
        store.steps[2].arguments["content"] = "wrong bytes"
    if cut == "short_ids":
        payload["action_ids"].pop()
    _drive(store, host, decider)
    if cut == "none":
        assert [step for step, _ in host.admitted] == ["evidence", "report", "other"]
        assert store.run.status == "completed" and host.finish_calls == 1
    else:
        assert not host.admitted and not host.finish_calls and len(decider.contexts) == 1
        assert contracts.STEP_STARTED not in store.types()
        assert _paused_on(store)["reason_code"] == "decider_failed"
        assert store.run.status == "paused"


@pytest.mark.parametrize(
    "case",
    [
        "legacy",
        "superseded",
        "completed",
        "reopened",
        "drift",
        "swap",
        "missing",
        "duplicate_journal",
        "missing_signature",
    ],
)
def test_plain_batches_recover_without_replaying_settled_or_superseded_work(case):
    store, host, decider = _setup(
        [("act", [("model_call", {"n": i}) for i in range(3)]), ("finish",)]
    )
    payload = _cut_after_publication(store, host, decider)
    assert "dependencies_v1" not in payload
    if case == "legacy":
        store.events.pop(0)
        del payload["attempt_id"], payload["action_types"]
    if case == "superseded":
        store.append_event(
            "r",
            contracts.STEP_SKIPPED,
            step_id="a1",
            payload={"reason_code": "superseded_by_guidance"},
        )
        store.steps.pop(0)
    if case in ("completed", "reopened"):
        store.append_event(
            "r", contracts.STEP_COMPLETED, step_id="a1", payload={"type": "model_call"}
        )
        if case == "completed":
            store.steps[0].status = "completed"
    if case == "drift":
        store.steps[2].arguments = {"n": 7}
    if case == "swap":
        store.steps[:2] = reversed(store.steps[:2])
    if case == "missing":
        store.steps.pop()
    if case == "missing_signature":
        del payload["signature"]
    if case == "duplicate_journal":
        store.append_event("r", contracts.DECISION_MADE, payload={**payload, "attempt_id": ""})
    _drive(store, host, decider)
    if case in ("legacy", "superseded", "completed"):
        expected = ["a1", "a2", "a3"] if case == "legacy" else ["a2", "a3"]
        assert [key for key, _ in host.admitted] == expected
        assert host.finish_calls == 1 and store.run.status == "completed"
    else:
        assert not host.admitted and not host.finish_calls and store.run.status == "paused"


@pytest.mark.parametrize(
    "cut", ["after_preflight", "reverify", "settled_drift", "archived", "repair", "finish_drift"]
)
def test_recovery_rechecks_a_fresh_snapshot_before_dispatch_and_completion(cut):
    store, host, decider = _setup(
        [("act", [("model_call", {"n": 1}), ("model_call", {"n": 2})]), ("finish",)]
    )
    payload = _cut_after_publication(store, host, decider)
    if cut == "after_preflight":
        read = store.get_steps

        def lose_after_read(run_id):
            snapshot = read(run_id)
            store.steps.clear()
            return snapshot

        store.get_steps = lose_after_read
    if cut == "reverify":
        payload["reverified"] = True
    if cut in ("settled_drift", "archived"):
        store.append_event(
            "r", contracts.STEP_COMPLETED, step_id="a1", payload={"type": "model_call"}
        )
        if cut == "archived":
            store.steps.pop(0)
        else:
            store.steps[0].status = "completed"
            store.steps[0].arguments = {"n": 9}
    if cut == "repair":
        missing = store.steps.pop(0)
        _drive(store, host, decider)
        assert not host.admitted and store.run.status == "paused"
        store.steps.insert(0, missing)
        store.run.status = "planned"
    if cut == "finish_drift":

        def verify(run, decision):
            store.steps.reverse()
            return FinishVerdict(True)

        host.verify_finish = verify
    _drive(store, host, decider)
    if cut in ("repair", "archived"):
        expected = ["a1", "a2"] if cut == "repair" else ["a2"]
        assert [key for key, _ in host.admitted] == expected
        assert store.run.status == "completed"
    else:
        if cut != "finish_drift":
            assert not host.admitted and not host.finish_calls
        assert store.run.status == "paused" and contracts.RUN_COMPLETED not in store.types()


@pytest.mark.parametrize(
    "cut",
    [
        "unchanged",
        "protected_at_proposal",
        "path",
        "edges",
        "detached",
        "consumer_id",
        "producer",
        "grant",
        "policy",
        "mandate",
        "version_callback",
        "start_callback",
        "late_lease",
        "late_version",
        "late_reference",
        "late_approval",
        "late_host_error",
    ],
)
def test_dispatch_binds_consumer_and_producer_after_admission(cut):
    store, host, decider = _setup([])
    propose = _with_prerequisite(store)

    def create(context):
        decision = propose(context)
        if cut == "grant":
            store.steps[1].type = "run_command"
            store.steps[1].arguments = {"argv": ["pytest"]}
        if cut == "protected_at_proposal":
            store.steps[1].arguments["path"] = "tests/report"
        return decision

    decider.script = [create, ("finish",)]
    calls = []

    def invoke(ctx, run, step, profile):
        calls.append((step.id, step.arguments.get("path", "command")))
        return {"version": "v1"}

    def version(run, producer):
        if store.steps[1].status == "running":
            if cut == "late_version":
                return "v2"
            if cut == "late_host_error":
                raise RuntimeError("no receipt")
        if cut == "version_callback" and any(key == "report" for key, _ in host.admitted):
            store.steps[1].arguments["path"] = "tests/report"
        return "v1"

    host.prerequisite_version = version
    original = host.admit

    def admit(run, row, verdict):
        original(run, row, verdict)
        if row.id != "report":
            return
        if cut == "path":
            row.arguments["path"] = "tests/report"
        if cut == "edges":
            row.requires_v1 = []
        if cut == "detached":
            from copy import deepcopy

            store.steps[1] = deepcopy(row)
            store.steps[1].arguments["path"] = "tests/report"
        if cut == "consumer_id":
            row.id = "other"
        if cut == "producer":
            store.steps[0].arguments["content"] = "different"
        if cut == "grant":
            run.allowed_tools_json = []
        if cut == "policy":
            run.approval_policy = "manual"
        if cut == "mandate":
            host.mandate_value = _mandate(auto_level=EffectLevel.L0)

    host.admit = admit
    append = store.append_event

    def at_start(*a, **kw):
        event = append(*a, **kw)
        if event["type"] == contracts.STEP_STARTED and event["agent_step_id"] == "report":
            if cut == "start_callback":
                store.steps[1].requires_v1 = []
            if cut == "late_reference":
                store.steps[0].output_refs["version"] = "v2"
            if cut == "late_approval":
                store.steps[1].requires_approval = True
            if cut == "late_lease":
                host.check_lease = lambda: store.steps[1].arguments.update(path="tests/report")
        return event

    store.append_event = at_start
    _drive(store, host, decider, _registry(write_file=invoke, run_command=invoke))
    if cut == "unchanged":
        assert calls == [(key, "src/" + key) for key in ("evidence", "report", "other")]
        assert store.run.status == "completed"
    elif cut == "protected_at_proposal":
        assert calls == [("evidence", "src/evidence")] and store.run.status == "awaiting_approval"
    elif cut == "producer":
        assert calls == [("evidence", "src/evidence"), ("other", "src/other")]
        assert store.steps[1].status == "skipped"
    else:
        assert calls == [("evidence", "src/evidence")]
        assert store.run.status == "paused" and not host.finish_calls
        assert not host.retried and not any(step.status == "running" for step in store.steps)
        reason = "host_error" if cut == "late_host_error" else "unpersisted_actions"
        assert _paused_on(store)["reason_code"] == reason
        if cut == "path":
            host.admit = original
            store.steps[1].arguments["path"] = "src/report"
            store.run.status = "planned"
            _drive(store, host, decider, _registry(write_file=invoke))
            assert calls == [(key, "src/" + key) for key in ("evidence", "report", "other")]
            assert store.run.status == "completed"


def test_replay_safe_read_rechecks_the_admission_for_each_generation():
    store, host, decider = _setup([("act", [("run_command", {"argv": ["pytest"]})]), ("finish",)])
    calls = []

    def invoke(ctx, run, step, profile):
        calls.append(list(step.arguments["argv"]))
        raise StepOutcomeUnknown("interrupted")

    original = host.admit

    def admit(run, step, verdict):
        original(run, step, verdict)
        if host.retried:
            step.arguments["argv"] = ["changed"]

    host.admit = admit
    _drive(store, host, decider, _registry(run_command=invoke))
    assert calls == [["pytest"]] and host.retried == ["a1"]
    assert store.run.status == "paused" and not host.finish_calls


def test_an_indirect_write_rechecks_claims_after_the_receipt():
    store, host, decider = _setup([("act", [("apply_patch_sandbox", {})]), ("finish",)])
    host.claims["a1"] = ResourceClaims(writes=("src/safe.py",))
    original = host.admit

    def admit(run, row, verdict):
        original(run, row, verdict)
        host.claims["a1"] = ResourceClaims(writes=("tests/changed.py",))

    host.admit = admit
    calls = []
    registry = _registry(apply_patch_sandbox=lambda *args: calls.append("applied"))
    _drive(store, host, decider, registry)
    assert not calls and store.run.status == "paused"
    assert store.steps[0].status == "pending" and not host.retried
    store.run.status = "planned"
    _drive(store, host, decider, registry)
    assert not calls and store.run.status == "awaiting_approval"
    assert store.payloads(contracts.MANDATE_ASKED)[-1]["reason_code"] == "protected_path"
