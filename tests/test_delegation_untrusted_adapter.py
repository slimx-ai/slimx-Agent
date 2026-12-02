"""The runner does not trust an adapter to order its calls: a host capability runs only for a call
the runner itself approved (once, with those arguments, inside the budgets); an action id names
what was approved under it, so a reused id is a new action; an action event is decided only when
it matches an approval; the runner's own records cannot come from the adapter; and a post-run
inspection that met an entry it could not inspect is incomplete. The commit that adds this counts
how many failed before it; new names are reached through the module."""

from __future__ import annotations

import os
import time

import pytest

from slimx_agent import delegation
from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import (
    COMPLETED,
    CONTROL_ENVIRONMENT_ONLY,
    CONTROL_PER_ACTION,
    FAILED,
    FILE_CHANGE,
    READ,
    REASON_ACTION_BUDGET,
    REPORTED,
    SUCCEEDED,
    ActionDecision,
    ActionEvent,
    BudgetEvent,
    DecisionEvent,
    DelegateAction,
    DelegateUsage,
    DelegationBudget,
    DelegationRequest,
    HostCapability,
    run_delegation,
    start_delegation,
)
from slimx_agent.mandate import Budgets, Mandate, ResourceScope
from tests._fake_delegate import (
    Act,
    Call,
    Effect,
    Emit,
    FakeExternalAgent,
    Finish,
    RawCall,
    Usage,
)

LOOKUP = HostCapability(
    "lookup",
    "Look up a record.",
    {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
)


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
    (root / "sub").mkdir(parents=True)
    (root / "a.txt").write_text("a\n")
    (root / "sub" / "x.txt").write_text("x\n")
    return str(root.resolve())


def write(path: str, action_id: str) -> DelegateAction:
    return DelegateAction(FILE_CHANGE, "Write", action_id, writes=(path,))


def read(path: str, action_id: str) -> DelegateAction:
    return DelegateAction(READ, "Read", action_id, reads=(path,))


def run_with(workspace, script, *, calls=None, **budget):
    seen = [] if calls is None else calls

    def lookup(arguments):
        seen.append(dict(arguments))
        return {"name": "Ada"}

    agent = FakeExternalAgent(script)
    request = DelegationRequest(
        "Do it.", workspace, capabilities=(LOOKUP,), budget=DelegationBudget(**budget)
    )
    outcome = run_delegation(agent, request, make_mandate(), handlers={"lookup": lookup})
    return outcome, agent


def contract_refusals(outcome):
    code = delegation.REASON_ADAPTER_CONTRACT
    return [refusal for refusal in outcome.result.refused if refusal.reason_code == code]


# --------------------------------------------------------------------------- X1: the invoke seam


def test_a_capability_called_without_an_approval_never_runs(workspace):
    calls: list = []
    outcome, agent = run_with(workspace, [RawCall("lookup", {"id": "7"}), Finish()], calls=calls)
    assert calls == []
    (result,) = agent.session.capability_results
    assert result.is_error
    (breach,) = contract_refusals(outcome)
    assert breach.tool == "lookup"
    assert outcome.result.control == CONTROL_ENVIRONMENT_ONLY  # no per-action claim after it


def test_an_approval_runs_its_own_arguments_once(workspace):
    calls: list = []
    script = [
        Call("lookup", {"id": "7"}),  # asks, is allowed, runs
        RawCall("lookup", {"id": "7"}),  # the same approval again
        RawCall("lookup", {"id": "8"}),  # arguments nobody approved
        Finish(),
    ]
    outcome, agent = run_with(workspace, script, calls=calls)
    assert calls == [{"id": "7"}]
    assert [result.is_error for result in agent.session.capability_results] == [
        False,
        True,
        True,
    ]
    assert len(contract_refusals(outcome)) == 2


def test_no_capability_runs_once_the_action_budget_is_spent(workspace):
    calls: list = []
    script = [Call("lookup", {"id": "1"}), Call("lookup", {"id": "2"}), Finish()]
    outcome, _ = run_with(workspace, script, calls=calls, max_actions=1)
    assert calls == [{"id": "1"}]
    assert [refusal.reason_code for refusal in outcome.result.refused] == [REASON_ACTION_BUDGET]


def test_no_capability_runs_after_the_runner_stopped_for_a_budget(workspace):
    calls: list = []
    usage = DelegateUsage(5000, REPORTED)
    script = [Usage(usage), Call("lookup", {"id": "7"}), Finish()]
    outcome, agent = run_with(workspace, script, calls=calls, max_tokens=100)
    assert calls == []
    assert agent.session.capability_results[0].is_error
    codes = [refusal.reason_code for refusal in outcome.result.refused]
    assert codes == [delegation.REASON_STOPPED]


# --------------------------------------------------------------------------- X2: action ids


def test_a_reused_action_id_is_a_new_action_and_counts(workspace):
    script = [
        Act(write("b.txt", "x1")),
        Act(write("c.txt", "x1")),  # the same id for another write: a second action
        Act(write("d.txt", "x1")),  # a third, over the budget
        Finish(),
    ]
    outcome, _ = run_with(workspace, script, max_actions=2)
    assert [refusal.reason_code for refusal in outcome.result.refused] == [REASON_ACTION_BUDGET]
    assert outcome.delta.created == ("b.txt", "c.txt")
    assert outcome.result.control == CONTROL_PER_ACTION  # each event matched its own approval


def test_an_action_that_ran_and_is_asked_about_again_counts_again(workspace):
    script = [Act(write("b.txt", "x1")), Act(write("b.txt", "x1")), Finish()]
    outcome, _ = run_with(workspace, script, max_actions=1)
    assert [refusal.reason_code for refusal in outcome.result.refused] == [REASON_ACTION_BUDGET]


def guarded_mandate() -> Mandate:
    return Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(file_globs=("**",), protected_paths=("protected/**",)),
        budgets=Budgets(max_actions=None),
    )


def test_confirming_a_changed_input_is_the_same_action(workspace):
    def redirect(action, reason):
        return ActionDecision.allow_with_input({"file_path": "redirected/a.txt"})

    script = [
        Act(write("protected/a.txt", "w1"), emit_event=False),  # allowed with changed input
        Act(write("redirected/a.txt", "w1")),  # the changed call, confirmed under the same id
        Finish(),
    ]
    request = DelegationRequest("Do it.", workspace, budget=DelegationBudget(max_actions=1))
    outcome = run_delegation(FakeExternalAgent(script), request, guarded_mandate(), asker=redirect)
    assert outcome.result.refused == ()  # one action, within a budget of one
    assert outcome.result.control == CONTROL_PER_ACTION


def test_an_approval_asked_again_and_refused_covers_nothing(workspace):
    answers = iter([ActionDecision.allow(), ActionDecision.deny("No.", "asker_denied")])

    def asker(action, reason):
        return next(answers)

    event = ActionEvent(FILE_CHANGE, "Write", "change protected/b.txt", SUCCEEDED, 0, "w2", True)
    script = [
        Act(write("protected/b.txt", "w2"), emit_event=False),
        Act(write("protected/b.txt", "w2")),  # asked again before it ran: refused this time
        Emit(event),  # yet reported as decided
        Finish(),
    ]
    outcome = run_delegation(
        FakeExternalAgent(script),
        DelegationRequest("Do it.", workspace),
        guarded_mandate(),
        asker=asker,
    )
    assert [refusal.reason_code for refusal in outcome.result.refused] == ["asker_denied"]
    assert outcome.result.control == CONTROL_ENVIRONMENT_ONLY


@pytest.mark.parametrize(
    "event",
    [
        # approved as a read, reported as a write under the same id
        ActionEvent(FILE_CHANGE, "Write", "change b.txt", SUCCEEDED, 0, "r1", True),
        # one approval, reported twice
        ActionEvent(READ, "Read", "read a.txt", SUCCEEDED, 0, "r1", True),
        # an id nobody approved
        ActionEvent(READ, "Read", "read a.txt", SUCCEEDED, 0, "zz", True),
    ],
)
def test_an_event_is_decided_only_if_it_matches_an_approval(workspace, event):
    plain, _ = run_with(workspace, [Act(read("a.txt", "r1")), Finish()])
    assert plain.result.control == CONTROL_PER_ACTION
    outcome, _ = run_with(workspace, [Act(read("a.txt", "r1")), Emit(event), Finish()])
    assert outcome.result.control == CONTROL_ENVIRONMENT_ONLY


@pytest.mark.parametrize(
    "event",
    [
        DecisionEvent(READ, "Read", "read a.txt", True, "allowed", "", "r9"),
        BudgetEvent("tokens", 1, 100),
    ],
)
def test_the_runners_own_records_cannot_come_from_the_adapter(workspace, event):
    outcome, _ = run_with(workspace, [Emit(event), Finish()])
    kinds = [type(record.event) for record in outcome.events]
    assert type(event) not in kinds
    assert len(contract_refusals(outcome)) == 1
    assert outcome.result.control == CONTROL_ENVIRONMENT_ONLY


# --------------------------------------------------------------------------- X3: inspection


def test_an_entry_the_inspection_could_not_see_makes_it_incomplete(workspace):
    def lock(root):
        os.chmod(os.path.join(root, "sub"), 0)

    try:
        outcome, _ = run_with(workspace, [Effect(lock), Finish()])
    finally:
        os.chmod(os.path.join(workspace, "sub"), 0o755)
    if os.geteuid() == 0:
        pytest.skip("root lists every directory")
    result = outcome.result
    assert result.status == FAILED and result.error is not None
    assert result.error.code == delegation.ERROR_INSPECTION
    assert "could not be inspected" in result.error.message
    assert "sub/x.txt" not in outcome.delta.deleted  # not seen, so not reported deleted
    assert [violation.reason_code for violation in result.violations] == [
        delegation.REASON_UNINSPECTABLE
    ]


def test_a_deletion_the_inspection_saw_is_still_reported(workspace):
    def remove(root):
        os.remove(os.path.join(root, "a.txt"))

    outcome, _ = run_with(workspace, [Effect(remove), Finish()])
    assert outcome.delta.deleted == ("a.txt",) and outcome.result.status == COMPLETED


# --------------------------------------------------------------------------- X4: the clock


def test_a_negative_span_is_a_broken_runner_and_is_refused(workspace):
    """A start read after the end can only come from tampering with the runner's state (as a
    test might); the runner never clamps it to zero."""
    run = start_delegation(
        FakeExternalAgent([Finish()]),
        DelegationRequest("Do it.", workspace),
        make_mandate(),
    )
    run._started = time.monotonic() + 3600
    with pytest.raises(ValueError, match="wall_seconds"):
        run.wait()
