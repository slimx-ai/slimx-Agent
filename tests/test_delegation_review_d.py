"""The second security review of the delegation runner (on 66e163b): usage counted before a
session ended without a final figure is a lower bound the parent must settle (defect 2), the
mandate's ``max_actions`` caps a delegation (defect 3), and a request may name its workspace's
identity while a result hands back the reference that resumes its session (defect 1). The
commit that adds these fixes counts how many failed before it; new names are reached through
the module."""

from __future__ import annotations

import pytest

from slimx_agent import delegation
from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import (
    COMPLETED,
    ERROR_DID_NOT_STOP,
    ESTIMATED,
    FILE_CHANGE,
    REASON_ACTION_BUDGET,
    REPORTED,
    UNKNOWN_USAGE,
    Consumption,
    DelegateAction,
    DelegateUsage,
    DelegationBudget,
    DelegationRequest,
    DelegationResult,
    RemainingBudget,
    effective_budget,
    remaining_after,
    run_delegation,
)
from slimx_agent.mandate import Budgets, Mandate, ResourceScope
from tests._fake_delegate import Act, Block, FakeExternalAgent, Finish, Usage


def make_mandate(budgets: Budgets | None = None) -> Mandate:
    return Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(file_globs=("**",), protected_paths=("**/.git", "**/.env*")),
        budgets=budgets or Budgets(),
    )


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("x = 1\n")
    return str(root.resolve())


def request_for(workspace, **kwargs):
    return DelegationRequest("Do the thing.", workspace, **kwargs)


def write(index: int) -> DelegateAction:
    return DelegateAction(FILE_CHANGE, "Write", f"w{index}", writes=(f"src/f{index}.py",))


# --------------------------------------------------------------------------- 2. lower bounds


def test_a_lower_bound_is_recorded_but_the_parent_must_settle_it():
    lower = delegation.LOWER_BOUND
    usage = DelegateUsage(15, lower, 0.01, lower)
    consumed = Consumption(usage, wall_seconds=1.0, actions=2)
    assert consumed.unknown == frozenset({"tokens", "cost"})
    remaining = RemainingBudget(tokens=1000, cost=1.0, wall_seconds=10.0, actions=5)
    after = remaining_after(remaining, consumed)
    assert after.unknown == frozenset({"tokens", "cost"})
    assert (after.tokens, after.cost, after.actions) == (None, None, 3)
    assert delegation.lower_bound(DelegateUsage(5, REPORTED, 0.1, ESTIMATED)) == DelegateUsage(
        5, lower, 0.1, lower
    )
    assert delegation.lower_bound(UNKNOWN_USAGE) == UNKNOWN_USAGE
    with pytest.raises(ValueError, match="lower_bound"):
        DelegateUsage(5, "approximate")


def test_a_session_that_did_not_stop_reports_its_partial_usage_as_a_lower_bound(workspace):
    agent = FakeExternalAgent(
        [Usage(DelegateUsage(15, REPORTED)), Block(ignore_stop=True, seconds=5)]
    )
    request = request_for(workspace, budget=DelegationBudget(max_wall_seconds=0.2))
    remaining = RemainingBudget(tokens=1000)
    outcome = run_delegation(
        agent, request, make_mandate(), interrupt_grace=0.2, remaining=remaining
    )
    result = outcome.result
    assert result.error is not None and result.error.code == ERROR_DID_NOT_STOP
    assert (result.usage.tokens, result.usage.tokens_basis) == (15, delegation.LOWER_BOUND)
    after = remaining_after(remaining, result.consumed)
    assert after.tokens is None and "tokens" in after.unknown  # not 985


def test_a_partial_figure_over_its_limit_still_marks_the_result(workspace):
    agent = FakeExternalAgent(
        [Usage(DelegateUsage(500, REPORTED)), Block(ignore_stop=True, seconds=5)]
    )
    request = request_for(workspace, budget=DelegationBudget(max_tokens=100))
    outcome = run_delegation(agent, request, make_mandate(), interrupt_grace=0.2)
    assert outcome.result.over_budget == ("tokens",)
    assert outcome.result.usage.tokens_basis == delegation.LOWER_BOUND


# --------------------------------------------------------------------------- 3. actions


def test_the_mandates_action_budget_caps_a_delegation(workspace):
    mandate = make_mandate(Budgets(max_actions=3))
    assert effective_budget(DelegationBudget(), mandate).max_actions == 3
    assert effective_budget(DelegationBudget(max_actions=10), mandate).max_actions == 3
    assert effective_budget(DelegationBudget(max_actions=2), mandate).max_actions == 2
    left = RemainingBudget(actions=1)
    assert effective_budget(DelegationBudget(), mandate, left).max_actions == 1
    unlimited = make_mandate(Budgets(max_actions=None))
    assert effective_budget(DelegationBudget(), unlimited).max_actions is None
    agent = FakeExternalAgent([*(Act(write(i)) for i in range(4)), Finish()])
    outcome = run_delegation(agent, request_for(workspace), mandate)
    assert outcome.result.status == COMPLETED
    assert [refusal.reason_code for refusal in outcome.result.refused] == [REASON_ACTION_BUDGET]
    assert outcome.result.consumed.actions == 3


# --------------------------------------------------------------------------- 1. resume


def test_a_request_names_its_workspace_identity_and_a_result_its_resume_reference():
    request = request_for("/ws", workspace_identity="sha256:snapshot")
    assert request.workspace_identity == "sha256:snapshot"
    assert request_for("/ws").workspace_identity is None
    for bad in ("", "   ", "x" * 1025, "a\nb"):
        with pytest.raises(ValueError, match="workspace_identity"):
            request_for("/ws", workspace_identity=bad)
    with pytest.raises(ValueError, match="workspace_identity"):
        request_for("/ws", workspace_identity=5)
    assert DelegationResult(COMPLETED).resume_token is None
    assert DelegationResult(COMPLETED, resume_token="s:n").to_dict()["resume_token"] == "s:n"
