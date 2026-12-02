"""The fourth security review (on b4c44cb): a budget over a figure the agent could not count
fully (an unknown or lower-bound cost or token figure) is reported as not enforced, and the
parent's remainder for it becomes unknown. The commit that adds this counts how many failed
before it; new names are reached through the module."""

from __future__ import annotations

import pytest

from slimx_agent import delegation
from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import (
    COMPLETED,
    ESTIMATED,
    FAILED,
    REPORTED,
    DelegateUsage,
    DelegationBudget,
    DelegationRequest,
    RemainingBudget,
    remaining_after,
    run_delegation,
)
from slimx_agent.mandate import Budgets, Mandate, ResourceScope
from tests._fake_delegate import FakeExternalAgent, Finish, Usage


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


def run_with(workspace, usage, **budget):
    agent = FakeExternalAgent([Usage(usage), Finish()])
    request = DelegationRequest("Do it.", workspace, budget=DelegationBudget(**budget))
    return run_delegation(agent, request, make_mandate()).result


def test_a_cost_known_only_as_a_lower_bound_leaves_the_cost_budget_unenforced(workspace):
    lower = delegation.LOWER_BOUND
    result = run_with(workspace, DelegateUsage(10, REPORTED, 0.5, lower), max_cost=1.0)
    assert result.status == COMPLETED and result.unenforced_budgets == ("cost",)
    after = remaining_after(RemainingBudget(cost=2.0), result.consumed)
    assert after.cost is None and "cost" in after.unknown
    over = run_with(workspace, DelegateUsage(10, REPORTED, 9.0, lower), max_cost=1.0)
    assert over.status == FAILED and over.over_budget == ("cost",)
    assert over.unenforced_budgets == ()  # a lower bound already over the limit is enforced


def test_unknown_or_partial_figures_under_a_budget_are_named(workspace):
    unknown = run_with(workspace, DelegateUsage(10, REPORTED), max_cost=1.0, max_tokens=100)
    assert unknown.unenforced_budgets == ("cost",)
    partial = run_with(
        workspace, DelegateUsage(10, delegation.LOWER_BOUND, 0.1, ESTIMATED), max_tokens=100
    )
    assert partial.unenforced_budgets == ("tokens",)
    counted = run_with(workspace, DelegateUsage(10, REPORTED, 0.1, ESTIMATED), max_cost=1.0)
    assert counted.unenforced_budgets == ()
    unlimited = run_with(workspace, DelegateUsage(10, REPORTED))
    assert unlimited.unenforced_budgets == ()
    assert "unenforced_budgets" in unknown.to_dict()
