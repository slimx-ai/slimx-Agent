"""A session's result cannot settle work still inside an admitted host handler."""

from __future__ import annotations

import threading

import pytest

from slimx_agent import delegation as d
from slimx_agent.actions import EffectLevel
from slimx_agent.mandate import Budgets, Mandate, ResourceScope


class EarlyResult:
    name = "early-result"
    capabilities = d.AgentCapabilities(approvals=d.APPROVALS_PER_ACTION, host_tools=True)

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.result_seen = threading.Event()
        self.replies = []

    def start(self, request, decide, emit, *, environment, invoke):
        self.invoke = invoke
        self.emit = emit
        action = d.DelegateAction(d.TOOL_CALL, "host", "call-1", capability="write", arguments={})
        assert decide(action).allowed
        self.worker = threading.Thread(target=lambda: self.replies.append(invoke("write", {})))
        self.worker.start()
        assert self.entered.wait(5)
        emit(d.FinishedEvent("done"))
        return self

    def wait(self, timeout=None):
        self.result_seen.set()
        return d.DelegationResult(d.COMPLETED, summary="done")

    def interrupt(self):
        return None

    def close(self):
        return None


def start(tmp_path, agent, handler, *, budget=None, **kwargs):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    capability = d.HostCapability(
        "write", "Write a file.", {"type": "object"}, level=EffectLevel.L2
    )
    request = d.DelegationRequest(
        "Write it.",
        str(workspace),
        capabilities=(capability,),
        budget=budget or d.DelegationBudget(),
    )
    mandate = Mandate(
        brief_digest="sha256:brief",
        actor="member",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(file_globs=("**",)),
        budgets=Budgets(max_actions=None),
    )
    return d.start_delegation(
        agent, request, mandate, handlers={"write": handler}, **kwargs
    ), workspace


@pytest.mark.parametrize("raises", [False, True])
def test_final_inspection_waits_for_admitted_handler(tmp_path, raises):
    agent = EarlyResult()

    def handler(arguments):
        agent.entered.set()
        assert agent.release.wait(5)
        (tmp_path / "workspace" / "kept.txt").write_text("kept")
        if raises:
            raise RuntimeError("after the write")
        return "written"

    run, workspace = start(tmp_path, agent, handler)
    done = threading.Event()
    outcomes = []

    def settle():
        outcomes.append(run.wait())
        done.set()

    waiter = threading.Thread(target=settle)
    waiter.start()
    try:
        assert agent.result_seen.wait(5)
        assert not done.wait(0.1), "settlement returned before the admitted write finished"
        refused = agent.invoke("write", {})
        assert refused.is_error
    finally:
        agent.release.set()
        agent.worker.join(5)
        waiter.join(5)
    assert done.is_set()
    assert (workspace / "kept.txt").read_text() == "kept"
    assert outcomes[0].delta.created == ("kept.txt",)
    assert agent.replies[0].is_error is raises
    assert run.wait() is outcomes[0]


def test_host_handler_cannot_wait_for_itself(tmp_path):
    agent = EarlyResult()
    holder = {}

    def handler(arguments):
        agent.entered.set()
        assert agent.release.wait(5)
        with pytest.raises(d.DelegationError, match="cannot wait for its own"):
            holder["run"].wait()
        return "done"

    run, _workspace = start(tmp_path, agent, handler)
    holder["run"] = run
    agent.release.set()
    outcome = run.wait()
    agent.worker.join(5)
    assert outcome.result.status == d.COMPLETED
    assert not agent.replies[0].is_error


def test_handler_event_callback_may_wait_after_handler_returns(tmp_path):
    agent = EarlyResult()
    holder = {}
    observed = []

    def handler(arguments):
        agent.entered.set()
        assert agent.release.wait(5)
        agent.emit(d.ProgressEvent("host work"))
        (tmp_path / "workspace" / "kept.txt").write_text("kept")
        return "written"

    def on_event(record):
        if isinstance(record.event, d.ProgressEvent):
            try:
                observed.append(holder["run"].wait())
            except d.DelegationError:
                observed.append("not settled")

    run, _workspace = start(tmp_path, agent, handler, on_event=on_event)
    holder["run"] = run
    agent.release.set()
    outcome = run.wait()
    agent.worker.join(5)
    assert not agent.worker.is_alive()
    # A callback delivered by the settling thread sees the outcome; on the handler's
    # thread before settlement it is explicitly refused instead of waiting on its producer.
    assert observed in (["not settled"], [outcome])
    assert outcome.delta.created == ("kept.txt",)


def test_handler_completion_counts_against_wall_budget(tmp_path, monkeypatch):
    agent = EarlyResult()
    now = [100.0]
    monkeypatch.setattr(d.time, "monotonic", lambda: now[0])

    def handler(arguments):
        agent.entered.set()
        assert agent.release.wait(5)
        now[0] = 106.0
        return "written"

    run, _workspace = start(tmp_path, agent, handler, budget=d.DelegationBudget(max_wall_seconds=5))
    agent.release.set()
    outcome = run.wait()
    agent.worker.join(5)
    assert outcome.result.status == d.FAILED
    assert outcome.result.error.code == d.ERROR_OVER_BUDGET
    assert outcome.result.consumed.wall_seconds == 6.0
    assert outcome.result.over_budget == (d.WALL_SECONDS,)
