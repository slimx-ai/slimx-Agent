"""A budget admits new work, not the settlement of a host-verified finish."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from test_objective_engine import Decider, Host, Run, Step, Store, _drive, _mandate, _registry

from slimx_agent import contracts, engine
from slimx_agent.mandate import Budgets
from slimx_agent.objective import FinishVerdict, Guidance, LeaseLost, Usage


class FinishingHost(Host):
    def __init__(self, store: Store, budgets: Budgets) -> None:
        super().__init__(store, _mandate(budgets=budgets))
        self.verdicts = ["queue", "accept"]
        self.source = "source-v1"
        self.artifacts: list[str] = []
        self.usage_rows: list[Usage] = []
        self.finish_ids: list[str] = []
        self.after_action: Callable[[], None] = lambda: None

    def verify_finish(self, run, decision):
        self.finish_calls += 1
        self.finish_ids.append(decision.decision_id)
        verdict = self.verdicts.pop(0) if self.verdicts else "accept"
        if verdict == "queue":
            self.store.steps.append(
                Step(
                    f"package-{len(self.store.steps) + 1}",
                    "run_command",
                    arguments={"argv": ["pytest"]},
                )
            )
            return FinishVerdict(False, "package queued", deferred=True)
        accepted = verdict == "accept" and all(
            s.status == "completed" and (s.output_refs or {}).get("source") == self.source
            for s in self.store.steps
        )
        return FinishVerdict(accepted, "" if accepted else "source or check does not match")

    def package(self, context, run, step, profile):
        self.artifacts.append(step.id)
        refs = {"artifact": step.id, "source": self.source}
        self.after_action()
        return refs


class MeteredFinisher(Decider):
    def __init__(self, store: Store, host: FinishingHost) -> None:
        super().__init__(store, [("finish",)])
        self.host = host

    def decide(self, run, context):
        decision = super().decide(run, context)
        self.host.usage_value = Usage(tokens=10, cost=0.25)
        self.host.usage_rows.append(self.host.usage_value)
        return decision


def setup(budgets: Budgets):
    store = Store(Run())
    host = FinishingHost(store, budgets)
    host.usage_value = Usage(tokens=0, cost=0)
    decider = MeteredFinisher(store, host)
    return store, host, decider, _registry(run_command=host.package)


def assert_settled_once(store, host, decider):
    assert store.run.status == "completed"
    assert len(decider.contexts) == len(host.usage_rows) == 1
    assert host.artifacts == ["package-1"]
    assert store.types().count(contracts.RUN_COMPLETED) == 1
    assert store.types().count(contracts.STEP_COMPLETED) == 1
    assert not store.payloads(contracts.BUDGET_EXHAUSTED)
    assert set(host.finish_ids) == {"d1"}


@pytest.mark.parametrize("limit", ["decisions", "tokens", "cost", "wall_seconds", "engine"])
def test_last_allowed_decision_settles_without_another_model_call(limit, monkeypatch):
    caps: dict[str, Any] = {"max_decisions": None}
    if limit == "engine":
        monkeypatch.setattr(engine, "ENGINE_MAX_DECISIONS_PER_DRIVE", 1)
    else:
        caps[f"max_{limit}"] = {"decisions": 1, "tokens": 10, "cost": 0.25, "wall_seconds": 10}[
            limit
        ]
    clock = [0.0]
    monkeypatch.setattr(engine, "_now", lambda: clock[0])
    store, host, decider, registry = setup(Budgets(**caps))
    host.after_action = lambda: clock.__setitem__(0, 10.0)
    _drive(store, host, decider, registry)
    assert_settled_once(store, host, decider)
    decisions = store.payloads(contracts.DECISION_MADE)
    assert [d.get("reverified", False) for d in decisions] == [False, True]


@pytest.mark.parametrize("limit", ["decisions", "tokens", "cost"])
def test_rejected_verification_cannot_spend_another_model_decision(limit):
    cap = {"decisions": 1, "tokens": 10, "cost": 0.25}[limit]
    store, host, decider, registry = setup(Budgets(**{f"max_{limit}": cap}))
    host.verdicts = ["queue", "reject"]
    _drive(store, host, decider, registry)
    assert store.run.status == "paused"
    assert host.finish_calls == 2  # the verdict was actually checked before budget refusal
    assert len(decider.contexts) == len(host.usage_rows) == 1
    assert store.payloads(contracts.BUDGET_EXHAUSTED)[-1]["limit"] == limit
    assert contracts.RUN_COMPLETED not in store.types()


@pytest.mark.parametrize("gate", ["actions", "engine_actions", "wall_seconds", "approval", "grant"])
def test_a_reverification_that_queues_work_keeps_execution_gates(gate, monkeypatch):
    caps: dict[str, Any] = {"max_decisions": 1}
    if gate == "actions":
        caps["max_actions"] = 1
    elif gate == "wall_seconds":
        caps["max_wall_seconds"] = 10
    elif gate == "engine_actions":
        monkeypatch.setattr(engine, "ENGINE_MAX_ACTIONS_PER_DRIVE", 1)
    clock = [0.0]
    monkeypatch.setattr(engine, "_now", lambda: clock[0])
    store, host, decider, registry = setup(Budgets(**caps))
    host.verdicts = ["queue", "queue", "reject"]

    def after():
        if gate == "wall_seconds":
            clock[0] = 10.0
        elif gate == "approval":
            store.run.approval_policy = "manual"
        elif gate == "grant":
            store.run.allowed_tools_json = []

    host.after_action = after
    _drive(store, host, decider, registry)
    assert len(store.steps) == 2 and host.artifacts == ["package-1"]
    assert len(decider.contexts) == len(host.usage_rows) == 1
    assert contracts.RUN_COMPLETED not in store.types()
    if gate == "approval":
        assert store.run.status == "awaiting_approval"
        assert store.steps[1].status == "awaiting_approval"
    elif gate == "grant":
        assert store.steps[1].status == "skipped"
    else:
        assert store.steps[1].status == "pending"
        assert store.payloads(contracts.BUDGET_EXHAUSTED)[-1]["limit"] == gate


def test_pending_guidance_cannot_be_bypassed_by_a_budget_free_finish():
    store, host, decider, registry = setup(Budgets(max_decisions=1))
    host.after_action = lambda: host.guidance.append(Guidance("g1", "Please change the result"))
    _drive(store, host, decider, registry)
    assert store.run.status == "paused" and host.finish_calls == 1
    assert len(host.guidance) == 1 and not host.applied
    assert len(decider.contexts) == len(host.usage_rows) == 1
    assert contracts.RUN_COMPLETED not in store.types()


@pytest.mark.parametrize("limit", ["tokens", "cost"])
@pytest.mark.parametrize("remaining", [False, True])
@pytest.mark.parametrize("status", ["pending", "approved"])
def test_model_work_queued_by_verification_requires_usage_allowance(limit, remaining, status):
    cap = {"tokens": 10, "cost": 0.25}[limit] * (2 if remaining else 1)
    store, host, decider, _ = setup(Budgets(**{f"max_{limit}": cap}))
    verify = host.verify_finish
    model_calls: list[str] = []

    def queue_model(run, decision):
        if host.finish_calls == 1:
            host.finish_calls += 1
            store.steps.append(Step("new-model", "model_call", status=status, arguments={}))
            return FinishVerdict(False, "model verification queued", deferred=True)
        return verify(run, decision)

    def model(context, run, step, profile):
        model_calls.append(step.id)
        return {"source": host.source}

    host.verify_finish = queue_model
    _drive(store, host, decider, _registry(run_command=host.package, model_call=model))
    assert host.artifacts == ["package-1"] and len(decider.contexts) == 1
    if remaining:
        assert model_calls == ["new-model"] and store.run.status == "completed"
    else:
        assert not model_calls and store.run.status == "paused"
        assert store.steps[-1].status == status
        assert [step for step, _ in host.admitted] == ["package-1"]
        assert store.payloads(contracts.BUDGET_EXHAUSTED)[-1]["limit"] == limit


@pytest.mark.parametrize("status", ["paused", "cancelled"])
def test_a_human_stop_during_the_last_action_prevents_verification(status):
    store, host, decider, registry = setup(Budgets(max_decisions=1))
    host.after_action = lambda: setattr(store.run, "status", status)
    _drive(store, host, decider, registry)
    assert store.run.status == status and host.finish_calls == 1
    assert contracts.RUN_COMPLETED not in store.types()


@pytest.mark.parametrize("status", ["paused", "cancelled"])
def test_a_human_stop_during_reverification_prevents_completion(status):
    store, host, decider, registry = setup(Budgets(max_decisions=1))
    verify = host.verify_finish

    def stop(run, decision):
        verdict = verify(run, decision)
        if verdict.accepted:
            store.run.status = status
        return verdict

    host.verify_finish = stop
    _drive(store, host, decider, registry)
    assert store.run.status == status and host.finish_calls == 2
    assert contracts.RUN_COMPLETED not in store.types()


@pytest.mark.parametrize(
    "boundary", ["action_settled", "finish_accepted", "direct_finish_accepted"]
)
def test_interrupted_settlement_resumes_without_duplicate_work_or_usage(boundary):
    store, host, decider, registry = setup(Budgets(max_decisions=1))
    if boundary == "direct_finish_accepted":
        host.verdicts = ["accept"]
    events = engine.execute_run_events(
        store, registry, store.run, profile=None, decider=decider, host=host
    )
    for _, event in events:
        payload = event.get("payload_json") or {}
        if (boundary == "action_settled" and event["type"] == contracts.STEP_COMPLETED) or (
            boundary != "action_settled"
            and event["type"] == contracts.DECISION_MADE
            and payload.get("accepted") is True
        ):
            break
    events.close()
    assert store.run.status == "running"
    _drive(store, host, decider, registry)
    if boundary == "direct_finish_accepted":
        assert store.run.status == "completed" and host.artifacts == []
        assert len(decider.contexts) == len(host.usage_rows) == 1
    else:
        assert_settled_once(store, host, decider)
    # A terminal re-drive is inert, including the completion hook and usage/artifacts.
    before = (list(store.events), list(host.artifacts), list(host.usage_rows), host.finish_calls)
    _drive(store, host, decider, registry)
    assert before == (store.events, host.artifacts, host.usage_rows, host.finish_calls)


@pytest.mark.parametrize("gate", ["lease", "unknown", "changed_source", "guidance"])
def test_a_resumed_finish_rechecks_authority_and_evidence(gate):
    store, host, decider, registry = setup(Budgets(max_decisions=1))
    events = engine.execute_run_events(
        store, registry, store.run, profile=None, decider=decider, host=host
    )
    for _, event in events:
        if event["type"] == contracts.STEP_COMPLETED:
            break
    events.close()
    if gate == "lease":
        host.lease_lost = True
        writes = store.writes
        with pytest.raises(LeaseLost):
            _drive(store, host, decider, registry)
        assert store.writes == writes
    else:
        if gate == "unknown":
            store.steps.append(
                Step(
                    "unknown-effect",
                    "write_file",
                    status="running",
                    arguments={"path": "src/unknown.txt", "content": "unconfirmed"},
                )
            )
        elif gate == "changed_source":
            host.source = "source-v2"
        else:
            host.guidance.append(Guidance("g1", "Different outcome required"))
        _drive(store, host, decider, registry)
        assert store.run.status == "paused"
        if gate == "unknown":
            assert store.payloads(contracts.RUN_PAUSED)[-1]["reason_code"] == "outcome_unknown"
            assert host.finish_calls == 1
        elif gate == "changed_source":
            assert host.finish_calls == 2
        else:
            assert host.finish_calls == 1 and not host.applied
    assert contracts.RUN_COMPLETED not in store.types()
    assert host.artifacts == ["package-1"]
    assert len(decider.contexts) == len(host.usage_rows) == 1


def test_lease_loss_during_reverification_prevents_any_further_write():
    store, host, decider, registry = setup(Budgets(max_decisions=1))
    verify = host.verify_finish
    writes: list[int] = []

    def lose_lease(run, decision):
        verdict = verify(run, decision)
        if verdict.accepted:
            writes.append(store.writes)
            host.lease_lost = True
        return verdict

    host.verify_finish = lose_lease
    with pytest.raises(LeaseLost):
        _drive(store, host, decider, registry)
    assert writes == [store.writes]
    assert contracts.RUN_COMPLETED not in store.types()


def test_repeated_deferrals_remain_bounded_at_the_decision_limit():
    store, host, decider, registry = setup(Budgets(max_decisions=1))
    host.verdicts = ["queue"] * 10
    _drive(store, host, decider, registry)
    assert store.payloads(contracts.RUN_PAUSED)[-1]["reason_code"] == "finish_deferred"
    assert len(decider.contexts) == len(host.usage_rows) == 1
    assert host.finish_calls == engine.MAX_DEFERRED_FINISHES
