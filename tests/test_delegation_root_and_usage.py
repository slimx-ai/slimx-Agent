"""The workspace is the directory pinned before the run: a root replaced during it (renamed away
and recreated, or swapped for a link) is a violation of its own, and nothing in whatever the path
names now is compared; an entry swapped while the walk runs is an error, never followed. And the
settled usage never goes below a cumulative figure the agent already reported. The commit that
adds this counts how many failed before it; new names are reached through the module."""

from __future__ import annotations

import os

import pytest

from slimx_agent import delegation
from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import (
    COMPLETED,
    CONTROL_ENVIRONMENT_ONLY,
    ESTIMATED,
    FAILED,
    REPORTED,
    DelegateUsage,
    DelegationRequest,
    RemainingBudget,
    UsageEvent,
    inspect_workspace,
    remaining_after,
    run_delegation,
)
from slimx_agent.mandate import Budgets, Mandate, ResourceScope
from tests._fake_delegate import Effect, Emit, FakeExternalAgent, Finish, Usage


def make_mandate() -> Mandate:
    return Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(file_globs=("**",)),  # permissive: any change inside is accepted
        budgets=Budgets(max_actions=None),
    )


@pytest.fixture
def layout(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "a.txt").write_text("a\n")
    other = tmp_path / "other"
    other.mkdir()
    (other / "x.txt").write_text("x\n")
    (other / "y.txt").write_text("y\n")
    return str(workspace.resolve()), str(other.resolve())


def run(workspace: str, script):
    return run_delegation(
        FakeExternalAgent(script), DelegationRequest("Do it.", workspace), make_mandate()
    )


# --------------------------------------------------------------------------- the root


def swapped_for_a_link_to_another_tree(other: str):
    def effect(workspace: str) -> None:
        os.rename(workspace, workspace + "-away")
        os.symlink(other, workspace)

    return effect


def renamed_and_recreated(workspace: str) -> None:
    os.rename(workspace, workspace + "-away")
    os.mkdir(workspace)
    with open(os.path.join(workspace, "a.txt"), "w") as handle:
        handle.write("a\n")  # the same content: only the directory changed


def linked_back_to_itself(workspace: str) -> None:
    os.rename(workspace, workspace + "-away")
    os.symlink(workspace + "-away", workspace)


@pytest.mark.parametrize(
    "replace",
    ["link to another tree", "renamed and recreated", "a link to the same directory"],
)
def test_a_replaced_workspace_root_is_its_own_violation(layout, replace):
    workspace, other = layout
    effect = {
        "link to another tree": swapped_for_a_link_to_another_tree(other),
        "renamed and recreated": renamed_and_recreated,
        "a link to the same directory": linked_back_to_itself,
    }[replace]
    outcome = run(workspace, [Effect(effect), Finish()])
    result = outcome.result
    assert result.status == FAILED and result.error is not None
    assert result.error.code == delegation.ERROR_POLICY_VIOLATION
    assert "replaced" in result.error.message
    assert [(v.path, v.change, v.reason_code) for v in result.violations] == [
        (".", "replaced", delegation.REASON_WORKSPACE_REPLACED)
    ]
    assert outcome.delta.changes == ()  # nothing from the other tree, no deletion


def test_an_untouched_root_still_compares_as_before(layout):
    workspace, _ = layout

    def change(root: str) -> None:
        with open(os.path.join(root, "b.txt"), "w") as handle:
            handle.write("b\n")

    outcome = run(workspace, [Effect(change), Finish()])
    assert outcome.result.status == COMPLETED and outcome.delta.created == ("b.txt",)


def test_a_file_swapped_for_a_link_while_the_walk_runs_is_never_followed(layout, monkeypatch):
    workspace, other = layout
    real = delegation._entry_stat

    def swap(entry):
        info = real(entry)
        if entry.name == "a.txt":  # seen as a file, then swapped for a link before it is read
            path = os.path.join(workspace, "a.txt")
            os.remove(path)
            os.symlink(os.path.join(other, "x.txt"), path)
        return info

    monkeypatch.setattr(delegation, "_entry_stat", swap)
    state = inspect_workspace(workspace).states["a.txt"]
    assert state.kind == "error" and state.digest.startswith("unreadable:")


def test_a_directory_swapped_for_a_link_while_the_walk_runs_is_never_followed(layout, monkeypatch):
    workspace, other = layout
    os.mkdir(os.path.join(workspace, "sub"))
    with open(os.path.join(workspace, "sub", "s.txt"), "w") as handle:
        handle.write("s\n")
    real = delegation._entry_stat

    def swap(entry):
        info = real(entry)
        if entry.name == "sub":  # seen as a directory, then swapped for a link before listed
            path = os.path.join(workspace, "sub")
            os.rename(path, path + "-away")
            os.symlink(other, path)
        return info

    monkeypatch.setattr(delegation, "_entry_stat", swap)
    states = inspect_workspace(workspace).states
    assert states["sub"].kind == "error"
    assert not any(path.startswith("sub/") for path in states)  # nothing of the other tree


# --------------------------------------------------------------------------- usage


def test_a_cumulative_counter_that_goes_down_keeps_the_greater_figure(layout):
    workspace, _ = layout
    script = [Usage(DelegateUsage(1000, REPORTED)), Usage(DelegateUsage(10, REPORTED)), Finish()]
    result = run(workspace, script).result
    assert (result.usage.tokens, result.usage.tokens_basis) == (1000, delegation.LOWER_BOUND)
    assert result.consumed.usage.tokens == 1000
    codes = [refusal.reason_code for refusal in result.refused]
    assert delegation.REASON_ADAPTER_CONTRACT in codes  # it contradicted itself
    assert result.control == CONTROL_ENVIRONMENT_ONLY


def test_a_final_figure_below_the_cumulative_one_is_not_accepted(layout):
    """Tokens reported as 1,000 during the run and 10 at the end, cost the same both times: the
    tokens settle at 1,000 (a lower bound), the cost stays as reported, and the parent gets
    back no budget that was spent."""
    workspace, _ = layout
    final = DelegateUsage(10, REPORTED, 0.5, ESTIMATED)
    script = [
        Usage(final),  # the figure the result will carry
        Emit(UsageEvent(DelegateUsage(1000, REPORTED, 0.5, ESTIMATED))),  # reported later
        Finish(),
    ]
    result = run(workspace, script).result
    usage = result.usage
    assert (usage.tokens, usage.tokens_basis) == (1000, delegation.LOWER_BOUND)
    assert (usage.cost, usage.cost_basis) == (0.5, ESTIMATED)
    after = remaining_after(RemainingBudget(tokens=5000, cost=2.0), result.consumed)
    assert after.tokens is None and "tokens" in after.unknown  # not 4,990
    assert after.cost == pytest.approx(1.5)
    codes = [refusal.reason_code for refusal in result.refused]
    assert codes == [delegation.REASON_ADAPTER_CONTRACT]


# --------------------------------------------------------------------------- the remaining paths


def test_a_path_that_names_no_directory_has_no_identity(layout):
    workspace, _ = layout
    assert delegation.directory_identity(os.path.join(workspace, "missing")) is None
    assert delegation.directory_identity(os.path.join(workspace, "a.txt")) is None
    assert delegation.directory_identity(workspace) is not None


def test_a_file_replaced_by_another_while_the_walk_runs_is_an_error(layout, monkeypatch):
    workspace, _ = layout
    real = delegation._entry_stat

    def swap(entry):
        info = real(entry)
        if entry.name == "a.txt":  # seen, then replaced by another file of the same name
            path = os.path.join(workspace, "a.txt")
            spare = path + ".new"
            with open(spare, "w") as handle:
                handle.write("not a\n")
            os.replace(spare, path)
        return info

    monkeypatch.setattr(delegation, "_entry_stat", swap)
    state = inspect_workspace(workspace).states["a.txt"]
    assert state.kind == "error"


def test_a_directory_replaced_by_another_while_the_walk_runs_is_an_error(layout, monkeypatch):
    workspace, _ = layout
    os.mkdir(os.path.join(workspace, "sub"))
    real = delegation._entry_stat

    def swap(entry):
        info = real(entry)
        if entry.name == "sub":
            path = os.path.join(workspace, "sub")
            os.rename(path, path + "-away")
            os.mkdir(path)
            with open(os.path.join(path, "planted.txt"), "w") as handle:
                handle.write("p\n")
        return info

    monkeypatch.setattr(delegation, "_entry_stat", swap)
    states = inspect_workspace(workspace).states
    assert states["sub"].digest == "unlistable:replaced" and "sub/planted.txt" not in states


def test_a_directory_that_cannot_be_listed_after_opening_is_an_error(layout, monkeypatch):
    workspace, _ = layout

    def refuse(path):
        raise PermissionError("no listing")

    monkeypatch.setattr(delegation.os, "scandir", refuse)
    states = inspect_workspace(workspace).states
    assert states[""].kind == "error" and states[""].digest == "unlistable:PermissionError"


def test_a_root_that_changes_while_the_baseline_is_taken_refuses_the_start(layout, monkeypatch):
    workspace, _ = layout
    real = delegation.inspect_workspace

    def elsewhere(path, limits=None, **kwargs):
        snapshot = real(path, limits, **kwargs)
        return delegation.WorkspaceSnapshot(snapshot.states, snapshot.incomplete, (0, 0))

    monkeypatch.setattr(delegation, "inspect_workspace", elsewhere)
    agent = FakeExternalAgent([Finish()])
    with pytest.raises(delegation.DelegationError, match="changed while it was inspected"):
        delegation.start_delegation(agent, DelegationRequest("Do it.", workspace), make_mandate())
    assert agent.sessions == []


def test_a_root_swapped_during_the_post_run_walk_is_caught_after_it(layout, monkeypatch):
    workspace, other = layout
    run = delegation.start_delegation(
        FakeExternalAgent([Finish()]), DelegationRequest("Do it.", workspace), make_mandate()
    )
    real = delegation.inspect_workspace

    def walk_then_swap(path, limits=None, **kwargs):
        snapshot = real(path, limits, **kwargs)
        swapped_for_a_link_to_another_tree(other)(workspace)
        return snapshot

    monkeypatch.setattr(delegation, "inspect_workspace", walk_then_swap)
    outcome = run.wait()
    assert [v.reason_code for v in outcome.result.violations] == [
        delegation.REASON_WORKSPACE_REPLACED
    ]
    assert outcome.delta.changes == ()


def test_a_cost_that_goes_down_keeps_the_greater_figure(layout):
    workspace, _ = layout
    script = [
        Usage(DelegateUsage(10, REPORTED, 0.5, ESTIMATED)),
        Usage(DelegateUsage(10, REPORTED, 0.2, ESTIMATED)),
        Finish(),
    ]
    usage = run(workspace, script).result.usage
    assert (usage.cost, usage.cost_basis) == (0.5, delegation.LOWER_BOUND)
    assert (usage.tokens, usage.tokens_basis) == (10, REPORTED)  # unchanged
