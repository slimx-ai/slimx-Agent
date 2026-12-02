"""The review of the pull request's first head: a session that finishes after a limit was passed
cannot slip past the runner's budgets between two polls, and every way a delegation ends
consults the limits (a session that raises, one that did not stop, an incomplete inspection).
The commit that adds this counts how many failed before it; new names are reached through the
module."""

from __future__ import annotations

import time

import pytest

from slimx_agent import delegation
from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import (
    APPROVALS_NONE,
    COMPLETED,
    ERROR_BUDGET,
    ERROR_DID_NOT_STOP,
    ERROR_INSPECTION,
    ERROR_INTERNAL,
    FAILED,
    INTERRUPTED,
    READ,
    REPORTED,
    AgentCapabilities,
    BudgetEvent,
    DelegateAction,
    DelegateUsage,
    DelegationBudget,
    DelegationRequest,
    SnapshotLimits,
    run_delegation,
    start_delegation,
)
from slimx_agent.mandate import Budgets, Mandate, ResourceScope
from tests._fake_delegate import Act, Block, Effect, FakeExternalAgent, Finish, Sneak, Usage


def make_mandate() -> Mandate:
    return Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(file_globs=("**",)),
        budgets=Budgets(),
    )


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("a\n")
    return str(root.resolve())


def request(workspace, **budget):
    return DelegationRequest("Do it.", workspace, budget=DelegationBudget(**budget))


def budget_events(outcome):
    return [record.event for record in outcome.events if isinstance(record.event, BudgetEvent)]


def slow(seconds):
    return Effect(lambda workspace: time.sleep(seconds))


def reads(count):
    return [
        Act(DelegateAction(READ, "Read", f"r{index}", reads=("a.txt",))) for index in range(count)
    ]


UNASKED = AgentCapabilities(approvals=APPROVALS_NONE, action_events=True)


def test_a_session_that_finishes_after_the_wall_limit_is_over_it(workspace):
    """The reviewer's case: done after 30 ms under a 10 ms limit, before the runner's first poll
    ended. The work still counts: the delta is computed and judged."""
    agent = FakeExternalAgent([Sneak("late.txt"), slow(0.03), Finish()])
    outcome = run_delegation(agent, request(workspace, max_wall_seconds=0.01), make_mandate())
    result = outcome.result
    assert result.status == FAILED and result.error is not None
    assert result.error.code == delegation.ERROR_OVER_BUDGET
    assert "wall_seconds" in result.error.message
    assert result.over_budget == ("wall_seconds",)
    assert result.consumed.wall_seconds is not None and result.consumed.wall_seconds >= 0.03
    (event,) = budget_events(outcome)
    assert (event.limit, event.maximum) == ("wall_seconds", 0.01) and event.value >= 0.03
    assert [change.path for change in outcome.delta.changes] == ["late.txt"]
    assert result.violations == ()


def test_an_action_budget_passed_just_before_the_result_is_not_evaded(workspace):
    """An agent that does not ask reports two actions under a one-action budget and finishes at
    once: the stop its events recorded is honoured."""
    agent = FakeExternalAgent([*reads(2), Finish()], capabilities=UNASKED)
    outcome = run_delegation(agent, request(workspace, max_actions=1), make_mandate())
    result = outcome.result
    assert result.status == FAILED and result.error is not None
    assert result.error.code == delegation.ERROR_OVER_BUDGET
    assert result.over_budget == ("actions",) and result.consumed.actions == 2
    (event,) = budget_events(outcome)
    assert (event.limit, event.value, event.maximum) == ("actions", 2, 1)


def test_a_limit_is_inclusive_a_figure_exactly_at_it_is_within(workspace):
    agent = FakeExternalAgent([*reads(2), Usage(DelegateUsage(100, REPORTED)), Finish()])
    agent.capabilities = UNASKED
    exact = run_delegation(agent, request(workspace, max_actions=2, max_tokens=100), make_mandate())
    assert exact.result.status == COMPLETED and exact.result.over_budget == ()
    assert budget_events(exact) == []
    # The wall clock, at the instant the result arrives: exactly at the limit is within it.
    run = start_delegation(
        FakeExternalAgent([Block(seconds=5)]),
        request(workspace, max_wall_seconds=10.0),
        make_mandate(),
    )
    real = run._started
    try:
        # A start where the sums below are exact; the real one is back before the run ends, so
        # the test does not depend on how far the machine's monotonic clock has run.
        run._started = 1000.0
        assert run._crossed(1010.0) == ()
        (late,) = run._crossed(1010.001)
        assert (late.limit, late.value, late.maximum) == ("wall_seconds", 10.001, 10.0)
    finally:
        run._started = real
        run.close()
        outcome = run.wait()
    assert outcome.result.consumed.wall_seconds is not None
    assert outcome.result.consumed.wall_seconds >= 0


def test_every_limit_passed_is_named_once(workspace):
    usage = DelegateUsage(5000, REPORTED, 2.5, delegation.ESTIMATED)
    agent = FakeExternalAgent([Usage(usage), slow(0.03), Finish()])
    budget = {"max_tokens": 1000, "max_cost": 1.0, "max_wall_seconds": 0.01}
    outcome = run_delegation(agent, request(workspace, **budget), make_mandate())
    assert set(outcome.result.over_budget) == {"tokens", "cost", "wall_seconds"}
    limits = sorted(event.limit for event in budget_events(outcome))
    assert limits == ["cost", "tokens", "wall_seconds"]


def test_a_result_well_inside_every_limit_is_unchanged(workspace):
    usage = DelegateUsage(10, REPORTED, 0.01, delegation.ESTIMATED)
    agent = FakeExternalAgent([*reads(1), Usage(usage), Finish("done")])
    budget = {"max_wall_seconds": 30.0, "max_actions": 5, "max_tokens": 1000, "max_cost": 1.0}
    outcome = run_delegation(agent, request(workspace, **budget), make_mandate())
    result = outcome.result
    assert (result.status, result.error, result.summary) == (COMPLETED, None, "done")
    assert result.over_budget == () and budget_events(outcome) == []
    assert result.consumed.actions == 1 and result.consumed.wall_seconds < 30.0


# --------------------------------------------------------------------------- the neighbours


def test_a_session_that_raises_after_a_limit_is_over_it_too(workspace):
    # Still working (no terminal event) when the limit passes, then its wait raises.
    agent = FakeExternalAgent([Block(seconds=5)], wait_error=RuntimeError("the session broke"))
    run = start_delegation(agent, request(workspace, max_wall_seconds=0.01), make_mandate())
    time.sleep(0.03)
    try:
        outcome = run.wait()
    finally:
        agent.session.close()
    result = outcome.result
    assert result.status == FAILED and result.error is not None
    assert result.error.code == ERROR_INTERNAL  # its own failure stands
    assert result.over_budget == ("wall_seconds",)
    assert [event.limit for event in budget_events(outcome)] == ["wall_seconds"]


# --------------------------------------------------------------------------- the security review


def test_the_wall_limit_is_judged_when_the_work_ended_not_after_the_clean_up(workspace):
    """The reviewer's reproduction, scaled: the harness finishes at once, the adapter's clean-up
    takes 0.3 s, the wall limit is 0.2 s. The runner even asks the session to stop while it
    cleans up; that is no budget stop, and the result stays completed."""
    agent = FakeExternalAgent([Finish("done", teardown=0.3)])
    outcome = run_delegation(agent, request(workspace, max_wall_seconds=0.2), make_mandate())
    result = outcome.result
    assert (result.status, result.error, result.over_budget) == (COMPLETED, None, ())
    assert budget_events(outcome) == []
    assert result.consumed.wall_seconds is not None and result.consumed.wall_seconds < 0.2
    assert agent.session.interrupted.is_set()  # asked to stop during its clean-up, harmlessly


def test_a_result_produced_after_the_limit_is_still_over_it_with_a_clean_up(workspace):
    """Codex's case with a clean-up after it: produced at 30 ms under a 10 ms limit."""
    agent = FakeExternalAgent([slow(0.03), Finish("done", teardown=0.05)])
    outcome = run_delegation(agent, request(workspace, max_wall_seconds=0.01), make_mandate())
    result = outcome.result
    assert result.status == FAILED and result.over_budget == ("wall_seconds",)
    assert result.consumed.wall_seconds is not None
    assert 0.03 <= result.consumed.wall_seconds < 0.08  # its end, not the end of its clean-up


def test_a_clean_up_that_never_ends_is_still_given_up_on(workspace):
    """A wall-clock stop after the work ended is no budget stop, but a session that never hands
    back its result is still closed and given up on."""
    agent = FakeExternalAgent([Finish("done", teardown=5.0)])
    outcome = run_delegation(
        agent, request(workspace, max_wall_seconds=0.05), make_mandate(), interrupt_grace=0.05
    )
    result = outcome.result
    assert result.error is not None and result.error.code == ERROR_DID_NOT_STOP
    assert "hand back its result" in result.error.message
    assert result.over_budget == () and budget_events(outcome) == []


def test_a_session_stopped_at_its_limit_names_it_in_over_budget(workspace):
    agent = FakeExternalAgent([Block(seconds=5)])
    outcome = run_delegation(agent, request(workspace, max_wall_seconds=0.05), make_mandate())
    result = outcome.result
    assert result.status == INTERRUPTED and result.error is not None
    assert result.error.code == ERROR_BUDGET
    assert result.over_budget == ("wall_seconds",)
    assert [event.limit for event in budget_events(outcome)] == ["wall_seconds"]


def test_a_session_that_did_not_stop_is_over_the_limit_it_was_stopped_for(workspace):
    agent = FakeExternalAgent([Block(ignore_stop=True, seconds=5)])
    outcome = run_delegation(
        agent, request(workspace, max_wall_seconds=0.1), make_mandate(), interrupt_grace=0.1
    )
    result = outcome.result
    assert result.error is not None and result.error.code == ERROR_DID_NOT_STOP
    assert result.over_budget == ("wall_seconds",)
    assert [event.limit for event in budget_events(outcome)] == ["wall_seconds"]  # recorded once


def test_an_incomplete_inspection_keeps_the_limit_that_was_passed(workspace):
    agent = FakeExternalAgent([Sneak("b.txt"), Sneak("c.txt"), slow(0.03), Finish()])
    outcome = run_delegation(
        agent,
        request(workspace, max_wall_seconds=0.01),
        make_mandate(),
        snapshot_limits=SnapshotLimits(max_entries=2),
    )
    result = outcome.result
    assert result.error is not None and result.error.code == ERROR_INSPECTION
    assert result.over_budget == ("wall_seconds",)
