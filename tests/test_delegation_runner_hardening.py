"""Hardening of the delegation runner after the security review: the workspace inspection never
raises and fails the result when it cannot see everything (item 4), and a usage figure over its
limit at the end marks the result (item 10). The commit that adds these fixes counts how many
failed before it; new names are reached through the module."""

from __future__ import annotations

import os

import pytest

from slimx_agent import delegation
from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import (
    COMPLETED,
    ERROR_BUDGET,
    ESTIMATED,
    FAILED,
    INTERRUPTED,
    REPORTED,
    BudgetEvent,
    DelegateUsage,
    DelegationBudget,
    DelegationError,
    DelegationRequest,
    run_delegation,
    start_delegation,
)
from slimx_agent.mandate import REASON_PROTECTED_PATH, Budgets, Mandate, ResourceScope
from tests._fake_delegate import Block, Effect, FakeExternalAgent, Finish, Sneak, Usage


def make_mandate() -> Mandate:
    return Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(file_globs=("**",), protected_paths=("**/.git", "**/.env*")),
        budgets=Budgets(),
    )


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("x = 1\n")
    return str(root.resolve())


def request_for(workspace, **kwargs):
    return DelegationRequest("Do the thing.", workspace, **kwargs)


def events_of(outcome, kind):
    return [record.event for record in outcome.events if isinstance(record.event, kind)]


# --------------------------------------------------------------------------- 4. inspection


def _deep(depth: int):
    def effect(workspace: str) -> None:
        path = workspace
        for _ in range(depth):  # os.makedirs recurses: build the chain one level at a time
            path = os.path.join(path, "d")
            os.mkdir(path)
        with open(os.path.join(path, "leaf.txt"), "w") as handle:
            handle.write("deep\n")

    return effect


def _remove_deep(top: str) -> None:
    """Remove a very deep tree without recursion (the test's own cleanup)."""
    chain = [top]
    while True:
        entries = [os.path.join(chain[-1], name) for name in os.listdir(chain[-1])]
        directories = [path for path in entries if os.path.isdir(path)]
        for path in entries:
            if not os.path.isdir(path):
                os.remove(path)
        if not directories:
            break
        chain.append(directories[0])
    for path in reversed(chain):
        os.rmdir(path)


def test_a_very_deep_tree_left_by_the_run_fails_the_result_instead_of_raising(workspace):
    agent = FakeExternalAgent([Effect(_deep(1100)), Sneak(".env", "TOKEN=x\n"), Finish()])
    try:
        outcome = run_delegation(agent, request_for(workspace), make_mandate())
    finally:
        _remove_deep(os.path.join(workspace, "d"))
    result = outcome.result
    assert result.status == FAILED
    assert result.error.code == delegation.ERROR_INSPECTION
    assert "could not be fully inspected" in result.error.message
    # What was inspected is kept: the protected write is still reported.
    assert (".env", "created", REASON_PROTECTED_PATH) in [
        (v.path, v.change, v.reason_code) for v in result.violations
    ]
    assert ".env" in outcome.delta.created


def test_an_entry_that_vanishes_while_inspected_is_recorded_and_flagged(workspace, monkeypatch):
    agent = FakeExternalAgent([Sneak("src/racy.txt", "x"), Finish()])
    run = start_delegation(agent, request_for(workspace), make_mandate())
    agent.session.done.wait(5)
    real = delegation._entry_stat

    def flaky(entry):
        if entry.name == "racy.txt":
            raise FileNotFoundError(entry.path)
        return real(entry)

    monkeypatch.setattr(delegation, "_entry_stat", flaky)
    outcome = run.wait()  # never raises
    (violation,) = outcome.result.violations
    assert (violation.path, violation.reason_code) == (
        "src/racy.txt",
        delegation.REASON_UNINSPECTABLE,
    )
    assert outcome.result.status == FAILED


def test_the_inspection_caps_fail_the_result_after_the_run(workspace):
    def many(workspace: str) -> None:
        for index in range(20):
            with open(os.path.join(workspace, f"f{index}.txt"), "w") as handle:
                handle.write("x")

    agent = FakeExternalAgent([Effect(many), Finish()])
    limits = delegation.SnapshotLimits(max_entries=10)
    outcome = run_delegation(agent, request_for(workspace), make_mandate(), snapshot_limits=limits)
    assert outcome.result.status == FAILED
    assert outcome.result.error.code == delegation.ERROR_INSPECTION
    assert "entries" in outcome.result.error.message


@pytest.mark.parametrize(
    ("limits", "needle"),
    [
        ({"max_entries": 1}, "entries"),
        ({"max_bytes": 3}, "bytes"),
        ({"max_depth": 0}, "deep"),
    ],
)
def test_the_inspection_caps_refuse_to_start_on_the_pre_run_snapshot(workspace, limits, needle):
    agent = FakeExternalAgent([Finish()])
    with pytest.raises(DelegationError, match=needle):
        start_delegation(
            agent,
            request_for(workspace),
            make_mandate(),
            snapshot_limits=delegation.SnapshotLimits(**limits),
        )
    assert agent.sessions == []


def test_an_unlistable_directory_left_by_the_run_is_flagged(workspace):
    def locked(workspace: str) -> None:
        path = os.path.join(workspace, "locked")
        os.mkdir(path)
        os.chmod(path, 0)

    agent = FakeExternalAgent([Effect(locked), Finish()])
    try:
        outcome = run_delegation(agent, request_for(workspace), make_mandate())
    finally:
        os.chmod(os.path.join(workspace, "locked"), 0o755)
    if os.geteuid() == 0:
        pytest.skip("root lists every directory")
    assert [v.reason_code for v in outcome.result.violations] == [delegation.REASON_UNINSPECTABLE]


def test_inspection_records_what_it_could_not_see():
    snapshot = delegation.WorkspaceSnapshot({}, "")
    assert snapshot.complete


# --------------------------------------------------------------------------- 10. over budget


@pytest.mark.parametrize(
    ("usage", "figure", "basis"),
    [
        (DelegateUsage(tokens=5000, tokens_basis=REPORTED), "tokens", "reported"),
        (DelegateUsage(cost=2.5, cost_basis=ESTIMATED), "cost", "estimated"),
    ],
)
def test_a_final_figure_over_its_limit_marks_the_result(workspace, usage, figure, basis):
    agent = FakeExternalAgent([Usage(usage), Finish("done")])  # finishes before any poll
    request = request_for(workspace, budget=DelegationBudget(max_tokens=1000, max_cost=1.0))
    outcome = run_delegation(agent, request, make_mandate())
    result = outcome.result
    assert result.status == FAILED and result.error.code == delegation.ERROR_OVER_BUDGET
    assert result.over_budget == (figure,)
    assert basis in result.error.message
    (event,) = [e for e in events_of(outcome, BudgetEvent) if e.limit == figure]
    assert event.value > event.maximum


def test_a_run_stopped_at_its_budget_keeps_its_interrupted_status(workspace):
    usage = DelegateUsage(tokens=5000, tokens_basis=REPORTED)
    agent = FakeExternalAgent([Usage(usage), Block(), Finish()])
    request = request_for(workspace, budget=DelegationBudget(max_tokens=1000))
    result = run_delegation(agent, request, make_mandate()).result
    assert result.status == INTERRUPTED and result.error.code == ERROR_BUDGET
    assert result.over_budget == ("tokens",)


def test_a_figure_within_its_limit_changes_nothing(workspace):
    usage = DelegateUsage(tokens=10, tokens_basis=REPORTED, cost=0.01, cost_basis=ESTIMATED)
    agent = FakeExternalAgent([Usage(usage), Finish()])
    request = request_for(workspace, budget=DelegationBudget(max_tokens=1000, max_cost=1.0))
    result = run_delegation(agent, request, make_mandate()).result
    assert result.status == COMPLETED and result.over_budget == ()
