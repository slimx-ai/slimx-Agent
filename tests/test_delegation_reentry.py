"""The host's ``on_event`` runs outside every lock of the run, in the order of the events: a
callback may call ``wait()`` (from the thread that is settling the outcome too), and the order
it sees is the log's. The commit that adds this counts how many failed before it."""

from __future__ import annotations

import threading

import pytest

from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import (
    INTERRUPTED,
    READ,
    REPORTED,
    AgentCapabilities,
    BudgetEvent,
    DelegateAction,
    DelegateUsage,
    DelegationBudget,
    DelegationRequest,
    DelegationResult,
    GuidanceRefused,
    ProgressEvent,
    start_delegation,
)
from slimx_agent.mandate import Budgets, Mandate, ResourceScope
from tests._fake_delegate import Act, FakeExternalAgent, Finish, Progress, Usage


def make_mandate() -> Mandate:
    return Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(file_globs=("**",)),
        budgets=Budgets(max_actions=None),
    )


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("a\n")
    return str(root.resolve())


def test_a_callback_may_call_wait_while_the_outcome_settles(workspace):
    """The reviewer's reproduction: the session reports usage past max_tokens and returns
    before the runner polls, so the budget event is recorded while the outcome settles; the
    callback that sees it calls wait() on the settling thread itself."""
    holder: dict = {}
    seen: list = []

    def on_event(record):
        if isinstance(record.event, BudgetEvent):
            seen.append(holder["run"].wait())
            try:
                holder["run"].send_guidance("too late")
            except GuidanceRefused:
                seen.append("refused")

    agent = FakeExternalAgent([Usage(DelegateUsage(5000, REPORTED)), Finish()])
    request = DelegationRequest("Do it.", workspace, budget=DelegationBudget(max_tokens=100))
    run = start_delegation(agent, request, make_mandate(), on_event=on_event)
    holder["run"] = run
    results: list = []
    waiter = threading.Thread(target=lambda: results.append(run.wait()), daemon=True)
    waiter.start()
    waiter.join(10)
    assert not waiter.is_alive(), "wait() never returned"
    (outcome,) = results
    assert seen == [outcome, "refused"]  # the callback got the settled outcome
    assert outcome.result.over_budget == ("tokens",)


class Interrupted(BaseException):
    """Not an Exception: what a callback raises is the host's own business (Ctrl-C, say)."""


class _Quiet:
    """A session that emits nothing and ends when closed."""

    def __init__(self) -> None:
        self.done = threading.Event()

    def send_guidance(self, text: str) -> None:
        raise GuidanceRefused("quiet")

    def interrupt(self) -> None:
        self.done.set()

    def close(self) -> None:
        self.done.set()

    def wait(self, timeout: float | None = None) -> DelegationResult | None:
        self.done.wait(timeout)
        return DelegationResult(INTERRUPTED, summary="closed") if self.done.is_set() else None


class Quiet:
    name = "quiet"
    capabilities = AgentCapabilities(interrupt=True)

    def start(self, request, decide, emit, *, environment, invoke):
        return _Quiet()


def test_a_callback_that_raises_past_exception_leaves_delivery_working(workspace):
    delivered: list = []

    def on_event(record):
        if getattr(record.event, "text", "") == "first":
            raise Interrupted
        delivered.append(record.event.text)

    run = start_delegation(
        Quiet(), DelegationRequest("Do it.", workspace), make_mandate(), on_event=on_event
    )
    try:
        with pytest.raises(Interrupted):
            run._emit(ProgressEvent("first"))
        assert run._delivering is None  # given up, so the next event is delivered
        run._emit(ProgressEvent("second"))
        assert delivered == ["second"] and not run._undelivered
    finally:
        run.close()
        run.wait()


def test_on_event_sees_every_event_once_in_the_logs_order(workspace):
    delivered: list = []
    script = [
        Progress("one"),
        Act(DelegateAction(READ, "Read", "r1", reads=(f"{workspace}/a.txt",))),
        Usage(DelegateUsage(5000, REPORTED)),
        Progress("two"),
        Finish(),
    ]
    request = DelegationRequest("Do it.", workspace, budget=DelegationBudget(max_tokens=100))
    run = start_delegation(
        FakeExternalAgent(script),
        request,
        make_mandate(),
        on_event=lambda record: delivered.append(record.sequence),
    )
    outcome = run.wait()
    logged = [record.sequence for record in outcome.events]
    assert delivered == logged == list(range(1, len(logged) + 1))
