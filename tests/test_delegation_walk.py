"""The workspace walk is relative to descriptors all the way down: a directory on the way to
another, swapped for a link while the walk runs, is an error at that directory and never
followed; the walk's descriptor count is bounded by the depth cap; and a result that
carries no usage settles the reported figures as lower bounds. The commit that adds this counts
how many failed before it."""

from __future__ import annotations

import os
import socket

import pytest

from slimx_agent import delegation
from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import (
    COMPLETED,
    ESTIMATED,
    REPORTED,
    DelegateUsage,
    DelegationBudget,
    DelegationRequest,
    RemainingBudget,
    SnapshotLimits,
    UsageEvent,
    inspect_workspace,
    remaining_after,
    run_delegation,
)
from slimx_agent.mandate import Budgets, Mandate, ResourceScope
from tests._fake_delegate import Emit, FakeExternalAgent, Finish


def make_mandate() -> Mandate:
    return Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(file_globs=("**",)),
        budgets=Budgets(max_actions=None),
    )


def test_a_directory_on_the_way_swapped_for_a_link_is_never_followed(tmp_path, monkeypatch):
    """The reviewer's reproduction: while the walk lists ``src/a``, ``src/a`` is renamed out of
    the workspace and a link to it put in its place, before ``src/a/b`` is opened."""
    workspace = tmp_path / "ws"
    (workspace / "src" / "a" / "b").mkdir(parents=True)
    (workspace / "src" / "a" / "b" / "deep.txt").write_text("deep\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    real = delegation._entry_stat

    def swap(entry):
        info = real(entry)
        if entry.name == "b" and not (outside / "a").exists():
            os.rename(workspace / "src" / "a", outside / "a")
            os.symlink(outside / "a", workspace / "src" / "a")
        return info

    monkeypatch.setattr(delegation, "_entry_stat", swap)
    snapshot = inspect_workspace(str(workspace))
    assert snapshot.states["src/a"].kind == "error"  # the entry that changed
    assert snapshot.states["src/a"].digest.startswith("unlistable:")  # a link: not followed
    assert "src/a/b/deep.txt" not in snapshot.states
    assert snapshot.errors == ("src/a",)


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="counts /proc/self/fd")
def test_the_walk_holds_each_ancestor_once_within_the_depth_cap(tmp_path, monkeypatch):
    """A chain past the depth cap is walked linearly, with every descriptor released."""
    workspace = tmp_path / "ws"
    deepest = workspace.joinpath(*["d"] * 140)
    deepest.mkdir(parents=True)
    (deepest / "f.txt").write_text("f\n")
    (workspace.joinpath(*["d"] * 60) / "g.txt").write_text("g\n")
    baseline = len(os.listdir("/proc/self/fd"))
    most = [0]
    directory_opens = []
    real_open = os.open

    def counting_open(*args, **kwargs):
        descriptor = real_open(*args, **kwargs)
        if args[1] & os.O_DIRECTORY:
            directory_opens.append(descriptor)
        most[0] = max(most[0], len(os.listdir("/proc/self/fd")) - baseline)
        return descriptor

    monkeypatch.setattr(delegation.os, "open", counting_open)
    snapshot = inspect_workspace(str(workspace))
    monkeypatch.undo()
    assert most[0] <= SnapshotLimits().max_depth + 2
    assert len(directory_opens) == SnapshotLimits().max_depth + len(workspace.parts)
    assert len(os.listdir("/proc/self/fd")) == baseline
    assert snapshot.states["/".join(["d"] * 129)].digest == "too_deep"
    assert "/".join(["d"] * 60) + "/g.txt" in snapshot.states
    assert "nested more than 128 deep" in snapshot.incomplete


def test_every_kind_of_entry_is_seen_as_before(tmp_path):
    """The untouched tree: many files, an unreadable file, an unlistable directory, one that is
    listable but not enterable, a FIFO, a socket, internal, external and dangling links, a hard
    link, and the depth cap; walked twice, the same snapshot."""
    workspace = tmp_path / "ws"
    many = workspace / "many"
    many.mkdir(parents=True)
    for index in range(3000):
        (many / f"f{index:04}.txt").write_text(str(index))
    (workspace / "unreadable.txt").write_text("u\n")
    (workspace / "locked").mkdir()
    (workspace / "locked" / "inside.txt").write_text("i\n")
    (workspace / "noexec").mkdir()
    (workspace / "noexec" / "x.txt").write_text("x\n")
    os.mkfifo(workspace / "fifo")
    server = socket.socket(socket.AF_UNIX)
    here = os.getcwd()
    os.chdir(workspace)
    try:
        server.bind("sock")
    finally:
        os.chdir(here)
    (workspace / "target.txt").write_text("t\n")
    os.symlink("target.txt", workspace / "internal")
    os.symlink(str(tmp_path), workspace / "external")
    os.symlink("nowhere", workspace / "dangling")
    os.link(workspace / "target.txt", workspace / "hard.txt")
    workspace.joinpath(*["d"] * 6).mkdir(parents=True)
    os.chmod(workspace / "unreadable.txt", 0)
    os.chmod(workspace / "locked", 0)
    os.chmod(workspace / "noexec", 0o444)
    limits = SnapshotLimits(max_depth=4)
    try:
        first = inspect_workspace(str(workspace), limits)
        second = inspect_workspace(str(workspace), limits)
    finally:
        os.chmod(workspace / "locked", 0o755)
        os.chmod(workspace / "noexec", 0o755)
        os.chmod(workspace / "unreadable.txt", 0o644)
        server.close()
    assert first == second
    states = first.states
    assert sum(path.startswith("many/") for path in states) == 3000
    assert states["fifo"].kind == "other" and states["sock"].kind == "other"
    assert states["internal"].target == "target.txt" and states["dangling"].target == "nowhere"
    assert states["external"].kind == "symlink"
    assert states["hard.txt"] == states["target.txt"]
    assert states["d/d/d/d/d"].digest == "too_deep"
    if os.geteuid() != 0:
        assert states["unreadable.txt"].digest == "unreadable:PermissionError"
        assert states["locked"].digest == "unlistable:PermissionError"
        assert states["noexec/x.txt"].digest == "uninspectable:PermissionError"


def test_a_result_without_usage_settles_the_reported_figures_as_lower_bounds(tmp_path):
    """The reviewer's reproduction: 120 tokens reported and 0.2 estimated during the run, then a
    result that says nothing about usage. Its total was never reported."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    reported = DelegateUsage(120, REPORTED, 0.2, ESTIMATED)
    agent = FakeExternalAgent([Emit(UsageEvent(reported)), Finish()])  # the result has none
    request = DelegationRequest(
        "Do it.", str(workspace), budget=DelegationBudget(max_tokens=1000, max_cost=1.0)
    )
    result = run_delegation(agent, request, make_mandate()).result
    assert result.status == COMPLETED
    assert result.usage == DelegateUsage(120, delegation.LOWER_BOUND, 0.2, delegation.LOWER_BOUND)
    assert result.unenforced_budgets == ("tokens", "cost")
    after = remaining_after(RemainingBudget(tokens=5000, cost=2.0), result.consumed)
    assert after.tokens is None and after.cost is None
    assert after.unknown >= {"tokens", "cost"}
    assert result.refused == ()  # no breach: the agent did not contradict itself


def test_a_workspace_that_cannot_be_opened_is_one_error(tmp_path):
    snapshot = inspect_workspace(str(tmp_path / "missing"))
    assert snapshot.root is None
    assert snapshot.states[""].digest == "unlistable:FileNotFoundError"
    assert snapshot.errors == ("",)
