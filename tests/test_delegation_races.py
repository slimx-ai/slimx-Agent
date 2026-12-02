"""Asks an adapter makes at the same time: the runner decides each one again when it commits it,
under one lock, so two asks held together inside the host's decision cannot both take the last
action, nor count one action twice, nor carry a person's approval of a file past a refusal. The
commit that adds this counts how many failed before it."""

from __future__ import annotations

import threading

import pytest

from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import (
    APPROVALS_PER_ACTION,
    COMPLETED,
    FILE_CHANGE,
    READ,
    REASON_ACTION_BUDGET,
    ActionDecision,
    AgentCapabilities,
    DelegateAction,
    DelegationBudget,
    DelegationRequest,
    DelegationResult,
    start_delegation,
)
from slimx_agent.mandate import Budgets, Mandate, ResourceScope


def make_mandate(**scope: tuple[str, ...]) -> Mandate:
    return Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(file_globs=("**",), **scope),
        budgets=Budgets(max_actions=None),
    )


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("a\n")
    (root / "b.txt").write_text("b\n")
    return str(root.resolve())


class _Session:
    def __init__(self) -> None:
        self.result: DelegationResult | None = None
        self.done = threading.Event()

    def send_guidance(self, text: str) -> None:
        raise NotImplementedError

    def interrupt(self) -> None:
        return None

    def close(self) -> None:
        return None

    def wait(self, timeout: float | None = None) -> DelegationResult | None:
        self.done.wait(timeout)
        return self.result


class Concurrent:
    """An agent whose harness asks about several actions at once, each from its own thread,
    once the test releases them (``go``); it then performs nothing and finishes."""

    name = "concurrent"
    capabilities = AgentCapabilities(approvals=APPROVALS_PER_ACTION)

    def __init__(self, actions: list[DelegateAction]) -> None:
        self.actions = actions
        self.go = threading.Event()
        self.decisions: list[ActionDecision] = []

    def start(self, request, decide, emit, *, environment, invoke):
        session = _Session()

        def ask(action: DelegateAction) -> None:
            self.go.wait(5)
            self.decisions.append(decide(action))

        threads = [threading.Thread(target=ask, args=(action,)) for action in self.actions]
        for thread in threads:
            thread.start()

        def finish() -> None:
            for thread in threads:
                thread.join(10)
            session.result = DelegationResult(COMPLETED, summary="done")
            session.done.set()

        threading.Thread(target=finish).start()
        return session


def held_together(run, monkeypatch, count: int = 2) -> None:
    """Make the host's decision wait until every ask is inside it: each has passed the runner's
    first look at the budget before any commits."""
    barrier = threading.Barrier(count, timeout=5)
    # The runner asks the policy through ``judge`` (``decide`` before it recorded approvals
    # only on commit), so the same test holds either.
    name = "judge" if hasattr(run.policy, "judge") else "decide"
    original = getattr(run.policy, name)

    def held(action):
        decided = original(action)
        barrier.wait()
        return decided

    monkeypatch.setattr(run.policy, name, held)


def read(path: str, action_id: str) -> DelegateAction:
    return DelegateAction(READ, "Read", action_id, reads=(path,))


def test_two_asks_at_once_cannot_both_take_the_last_action(workspace, monkeypatch):
    agent = Concurrent([read(f"{workspace}/a.txt", "r1"), read(f"{workspace}/b.txt", "r2")])
    request = DelegationRequest("Do it.", workspace, budget=DelegationBudget(max_actions=1))
    run = start_delegation(agent, request, make_mandate())
    held_together(run, monkeypatch)
    agent.go.set()
    outcome = run.wait()
    assert sorted(decision.allowed for decision in agent.decisions) == [False, True]
    assert [refusal.reason_code for refusal in outcome.result.refused] == [REASON_ACTION_BUDGET]
    assert run._allowed == 1


def test_the_same_action_asked_twice_at_once_is_one_action(workspace, monkeypatch):
    # A hook and a permission callback asking about one call at the same moment.
    same = read(f"{workspace}/a.txt", "r1")
    agent = Concurrent([same, same])
    request = DelegationRequest("Do it.", workspace, budget=DelegationBudget(max_actions=1))
    run = start_delegation(agent, request, make_mandate())
    held_together(run, monkeypatch)
    agent.go.set()
    outcome = run.wait()
    assert [decision.allowed for decision in agent.decisions] == [True, True]
    assert outcome.result.refused == () and run._allowed == 1
    assert len(run._approved["r1"]) == 1  # one approval under the id


def test_wait_from_two_threads_gives_one_outcome(workspace):
    run = start_delegation(Concurrent([]), DelegationRequest("Do it.", workspace), make_mandate())
    outcomes: list = []
    barrier = threading.Barrier(2, timeout=5)

    def wait() -> None:
        barrier.wait()
        outcomes.append(run.wait())

    threads = [threading.Thread(target=wait) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert len(outcomes) == 2 and outcomes[0] is outcomes[1]


def test_a_persons_approval_refused_at_the_commit_does_not_cover_the_file(workspace, monkeypatch):
    """Two writes to protected files, both approved by a person, under a budget of one: the one
    refused at the commit leaves no approval behind for the delta check."""

    def yes(action, reason):
        return ActionDecision.allow()

    writes = [
        DelegateAction(FILE_CHANGE, "Write", "w1", writes=(f"{workspace}/protected/one.txt",)),
        DelegateAction(FILE_CHANGE, "Write", "w2", writes=(f"{workspace}/protected/two.txt",)),
    ]
    agent = Concurrent(writes)
    request = DelegationRequest("Do it.", workspace, budget=DelegationBudget(max_actions=1))
    run = start_delegation(
        agent, request, make_mandate(protected_paths=("protected/**",)), asker=yes
    )
    held_together(run, monkeypatch)
    agent.go.set()
    outcome = run.wait()
    assert sorted(decision.allowed for decision in agent.decisions) == [False, True]
    assert [refusal.reason_code for refusal in outcome.result.refused] == [REASON_ACTION_BUDGET]
    assert len(run.policy.approved_writes) == 1  # only the committed one
