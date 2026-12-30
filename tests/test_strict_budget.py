"""One strict root, separate children, no provider sends outside the reserved amounts."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from slimx_agent.model import (
    ModelCapabilities,
    ModelMessage,
    ModelRefused,
    ModelReply,
    ModelRequest,
    ModelUsage,
)
from slimx_agent.objective import Usage
from slimx_agent.reference import StrictBudget
from slimx_agent.reference.state import MeteredModel, UsageMeter

REQUEST = ModelRequest("decide", (ModelMessage("user", "amount"),))


class Probe:
    capabilities = ModelCapabilities()

    def __init__(self, result):
        self.result = result
        self.calls = []

    def complete(self, request):
        self.calls.append(request)
        if isinstance(self.result, BaseException):
            raise self.result
        return ModelReply("reply", usage=self.result)


DEFAULT = Usage(10, 1)


def budget(path, maximum=DEFAULT, quote=DEFAULT):
    return StrictBudget(
        path, max_tokens=maximum.tokens, max_cost=maximum.cost, reserve_for=lambda request: quote
    )


def test_children_cannot_spend_the_same_allowance_after_a_lost_receipt(tmp_path):
    path = tmp_path / "shared"
    barrier = threading.Barrier(2)
    probe = Probe(TimeoutError("sent but receipt lost"))

    def child(name):
        port = MeteredModel(probe, UsageMeter(tmp_path / name), strict_budget=budget(path))
        barrier.wait()
        try:
            port.complete(REQUEST)
        except TimeoutError:
            return name
        except ModelRefused as refused:
            assert refused.limit == "tokens"

    with ThreadPoolExecutor(max_workers=2) as pool:
        (winner,) = [name for name in pool.map(child, ("left", "right")) if name]
    assert len(probe.calls) == 1
    root = budget(path)
    held = root.snapshot()
    (attempt,) = held.pending
    assert held.used == Usage(None, None)
    assert held.reserved == Usage(10, 1) and held.remaining == Usage(0, 0)
    retry = MeteredModel(probe, UsageMeter(tmp_path / winner), strict_budget=root)
    with pytest.raises(ModelRefused, match="reconcile"):
        retry.complete(REQUEST)
    assert len(probe.calls) == 1
    root.reconcile(attempt, Usage(4, 0.2))
    root.reconcile(attempt, Usage(4, 0.2))
    assert root.snapshot().used == Usage(4, 0.2)
    assert root.snapshot().remaining == Usage(6, 0.8)
    assert not root.snapshot().pending
    with pytest.raises(ValueError, match="conflicting"):
        root.reconcile(attempt, Usage(3, 0.2))
    probe.result = ModelUsage(2, 3, 0.3)
    resumed = MeteredModel(
        probe, UsageMeter(tmp_path / winner), strict_budget=budget(path, quote=Usage(6, 0.8))
    )
    resumed.complete(REQUEST)
    assert resumed.meter.calls == 2
    assert root.snapshot().remaining == Usage(1, 0.5)


@pytest.mark.parametrize(
    ("usage", "known", "held"),
    [
        (ModelUsage(3, 2, None), Usage(5, None), Usage(0, 1.0)),
        (ModelUsage(None, 2, 0.6), Usage(None, 0.6), Usage(10, 0.0)),
    ],
)
def test_partial_usage_settles_only_what_the_host_knows(tmp_path, usage, known, held):
    root = budget(tmp_path / "shared")
    meter = UsageMeter()
    port = MeteredModel(Probe(usage), meter, strict_budget=root)
    with pytest.raises(ModelRefused, match="reconcile"):
        port.complete(REQUEST)
    snapshot = root.snapshot()
    assert snapshot.used == known and snapshot.reserved == held
    assert (meter.tokens, meter.cost) == (known.tokens, known.cost)
    root.reconcile(snapshot.pending[0], Usage(5, 0.6))
    assert root.snapshot().remaining == Usage(5, 0.4)


@pytest.mark.parametrize("reason", [ModelRefused("declined"), KeyboardInterrupt()])
def test_explicit_refusal_releases_but_cancellation_holds(tmp_path, reason):
    root = budget(tmp_path / "shared")
    port = MeteredModel(Probe(reason), UsageMeter(), strict_budget=root)
    with pytest.raises(type(reason)):
        port.complete(REQUEST)
    if isinstance(reason, ModelRefused):
        assert root.snapshot().remaining == Usage(10, 1) and not port.meter.calls
    else:
        assert root.snapshot().remaining == Usage(0, 0) and port.meter.calls == 1


def test_strict_admission_requires_a_real_bound_and_preserves_zero(tmp_path):
    probe = Probe(ModelUsage(0, 0, 0))
    path = tmp_path / "shared"
    for quote in (Usage(None, 0), Usage(0, None), Usage(11, 0), Usage(0, 1.2)):
        with pytest.raises(ModelRefused):
            MeteredModel(probe, UsageMeter(), strict_budget=budget(path, quote=quote)).complete(
                REQUEST
            )
    assert not probe.calls
    root = budget(path, quote=Usage(0, 0))
    MeteredModel(probe, UsageMeter(), strict_budget=root).complete(REQUEST)
    assert root.snapshot().remaining == Usage(10, 1) and root.snapshot().used == Usage(0, 0)
    assert len(probe.calls) == 1


def test_strict_resume_rebuilds_child_spend_and_cannot_drop_the_root(tmp_path):
    from dataclasses import replace

    from test_reference import MODES, ScriptedModel, finish

    from slimx_agent.reference import run_objective

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    state = tmp_path / "state"
    script = ScriptedModel(
        [
            replace(finish("actions"), usage=ModelUsage(2, 1, None)),
            replace(finish("actions"), usage=ModelUsage(1, 1, 0.2)),
        ],
        MODES["actions"],
    )
    args = {"objective": "summarize", "workspace": workspace, "state_dir": state, "model": script}
    with pytest.raises(ValueError, match="outside"):
        run_objective(**args, strict_budget=budget(workspace / "ledger"))
    ledger = tmp_path / "shared"
    root = budget(ledger)
    notices = []
    out = run_objective(**args, strict_budget=root, announce=notices.append)
    assert "strict shared budget (0 pending)" in notices[0]
    assert any(
        "cost unknown/1.0 used, 1.0 reserved, 0.0 remaining" in line for line in out.evidence
    )
    assert out.status == "paused" and len(script.requests) == 1
    with pytest.raises(ValueError, match="original strict budget"):
        run_objective(**args, resume=True)
    with pytest.raises(ValueError, match="original strict budget"):
        run_objective(**args, resume=True, strict_budget=budget(tmp_path / "another"))
    (state / "usage.json").unlink()
    replay = run_objective(**args, resume=True, strict_budget=budget(ledger))
    assert replay.status == "paused" and len(script.requests) == 1
    assert UsageMeter(state / "usage.json").tokens == 3
    root.reconcile(root.snapshot().pending[0], Usage(None, 0.1))
    finished = run_objective(**args, resume=True, strict_budget=budget(ledger, quote=Usage(7, 0.9)))
    assert finished.status == "completed"
    assert len(script.requests) == 2 and UsageMeter(state / "usage.json").calls == 2
    assert root.snapshot().remaining == Usage(5, 0.7)


def test_late_reply_after_deadline_retains_full_reservation(tmp_path):
    from slimx_agent.reference.state import DeadlineModel

    release = threading.Event()
    entered = threading.Event()
    done = threading.Event()

    class Blocked(Probe):
        def complete(self, request):
            entered.set()
            release.wait(5)
            done.set()
            return super().complete(request)

    probe = Blocked(ModelUsage(1, 2, 0.3))
    root = budget(tmp_path / "shared")
    meter = UsageMeter()
    port = MeteredModel(
        DeadlineModel(probe, per_call=0.1, on_abandoned=meter.abandon), meter, strict_budget=root
    )
    try:
        with pytest.raises(ModelRefused, match="abandoned"):
            port.complete(REQUEST)
    finally:
        release.set()
    assert entered.wait(1) and done.wait(1) and meter.abandoned == 1
    assert len(root.snapshot().pending) == 1
    assert root.snapshot().remaining == Usage(0, 0)


@pytest.mark.parametrize("usage", [ModelUsage(8, 3, 1), ModelUsage(6, 4, 1.1)])
def test_a_broken_supplier_bound_is_counted_and_stops_other_attempts(tmp_path, usage):
    root = budget(tmp_path / "shared")
    probe = Probe(usage)
    for _ in range(2):
        with pytest.raises(ModelRefused, match="exceeded"):
            MeteredModel(probe, UsageMeter(), strict_budget=root).complete(REQUEST)
    assert len(probe.calls) == 1
    assert root.snapshot().used == Usage(usage.input_tokens + usage.output_tokens, usage.cost)


def test_token_only_child_and_root_limits_both_apply(tmp_path):
    probe = Probe(ModelUsage(1, 2, None))
    root = budget(tmp_path / "shared", maximum=Usage(12), quote=Usage(4))
    port = MeteredModel(probe, UsageMeter(), strict_budget=root, max_tokens=6)
    port.complete(REQUEST)
    with pytest.raises(ModelRefused, match="token bound"):
        port.complete(REQUEST)
    assert root.snapshot().remaining == Usage(9, None)
    assert not root.snapshot().pending and len(probe.calls) == 1
    assert port.meter.cost is None
    with pytest.raises(ValueError, match="owner changed"):
        MeteredModel(probe, port.meter)
    with pytest.raises(ValueError, match="owner changed"):
        MeteredModel(probe, port.meter, strict_budget=root, owner="other")
    advisory = MeteredModel(probe, UsageMeter())
    advisory.complete(REQUEST)
    with pytest.raises(ValueError, match="advisory"):
        MeteredModel(probe, advisory.meter, strict_budget=root)


def test_cost_only_reconciles_exact_prices_and_correlates_receipts(tmp_path):
    path = tmp_path / "shared"
    sent = []

    def record(attempt_id, request):
        assert request == REQUEST
        assert root.snapshot().pending == (attempt_id,)
        sent.append(attempt_id)

    root = StrictBudget(
        path, max_cost=0.3, reserve_for=lambda req: Usage(cost=0.1), before_send=record
    )
    probe = Probe(ModelUsage(cost=0.1))
    port = MeteredModel(probe, UsageMeter(), strict_budget=root)
    for _ in range(3):
        port.complete(REQUEST)
    with pytest.raises(ModelRefused, match="cost bound"):
        port.complete(REQUEST)
    assert len(set(sent)) == 3 and len(probe.calls) == 3
    assert root.snapshot().remaining == Usage(cost=0)
    assert "cost 0.3/0.3 used" in root.summary() and "tokens" not in root.summary()
    assert port.meter.tokens is None
    assert "amount" not in path.read_text()
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(ValueError, match="limits"):
        budget(path)
    path.unlink()
    with pytest.raises(ValueError, match="missing"):
        port.complete(REQUEST)
    assert len(probe.calls) == 3
    with pytest.raises(ValueError, match="specify"):
        budget(path, maximum=Usage())


def test_interrupted_settlement_persists_hold_and_retries_only_the_receipt(tmp_path, monkeypatch):
    from slimx_agent.reference import reservations

    ledger = tmp_path / "shared"
    root = budget(ledger)
    meter = tmp_path / "child"
    seen = []
    probe = Probe(ModelUsage(1, 1, 0.2))
    original = reservations.write_atomically

    def stop_after_send(path, text):
        if probe.calls:
            raise OSError("interrupted settlement")
        original(path, text)

    with monkeypatch.context() as patch:
        patch.setattr(reservations, "write_atomically", stop_after_send)
        with pytest.raises(OSError, match="interrupted settlement"):
            MeteredModel(probe, UsageMeter(meter), strict_budget=root).complete(REQUEST)
    (attempt,) = budget(ledger).snapshot().pending
    assert len(probe.calls) == 1
    assert budget(ledger).snapshot().reserved == Usage(10, 1)

    def lose_ack(path, text):
        original(path, text)
        seen.append(path)
        raise TimeoutError("receipt persisted but no acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(reservations, "write_atomically", lose_ack)
        with pytest.raises(TimeoutError, match="no acknowledgement"):
            root.reconcile(attempt, Usage(2, 0.2))
    assert seen == [ledger]
    recovered = budget(ledger)
    recovered.reconcile(attempt, Usage(2, 0.2))
    port = MeteredModel(probe, UsageMeter(meter), strict_budget=recovered)
    assert port.meter.calls == 1 and len(probe.calls) == 1
    assert recovered.snapshot().remaining == Usage(8, 0.8)
    assert not recovered.snapshot().pending


def test_advisory_final_call_and_invalid_strict_bound(tmp_path):
    from dataclasses import replace

    from test_reference import MODES, ScriptedModel, finish

    from slimx_agent.mandate import Budgets
    from slimx_agent.reference import reference_mandate, run_objective

    model = ScriptedModel(
        [replace(finish("actions"), usage=ModelUsage(2, 1, 1.1))], MODES["actions"]
    )
    notices = []
    outcome = run_objective(
        "finish",
        workspace=tmp_path,
        model=model,
        announce=notices.append,
        mandate=reference_mandate("finish", budgets=Budgets(max_cost=1)),
    )
    assert len(model.requests) == 1 and "advisory" in notices[0]
    assert any("advisory" in detail for detail in outcome.evidence)
    probe = Probe(ModelUsage(cost=0.1))
    root = budget(tmp_path / "ledger", quote=None)
    with pytest.raises(ModelRefused, match="explicit bound"):
        MeteredModel(probe, UsageMeter(), strict_budget=root).complete(REQUEST)
    assert not probe.calls
