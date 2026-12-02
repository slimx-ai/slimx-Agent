"""The runner does not trust an adapter to order its calls: a host capability runs only for a call
the runner itself approved (once, with those arguments, inside the budgets); an action id names
what was approved under it, so a reused id is a new action; an action event is decided only when
it matches an approval; the runner's own records cannot come from the adapter; and a post-run
inspection that met an entry it could not inspect is incomplete. The commit that adds this counts
how many failed before it; new names are reached through the module."""

from __future__ import annotations

import os
import time
from dataclasses import replace
from decimal import Decimal
from pathlib import PurePosixPath

import pytest

from slimx_agent import delegation
from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import (
    COMMAND,
    COMPLETED,
    CONTROL_ENVIRONMENT_ONLY,
    CONTROL_PER_ACTION,
    FAILED,
    FILE_CHANGE,
    READ,
    REASON_ACTION_BUDGET,
    REPORTED,
    SUCCEEDED,
    TOOL_CALL,
    ActionDecision,
    ActionEvent,
    BudgetEvent,
    DecisionEvent,
    DelegateAction,
    DelegateUsage,
    DelegationBudget,
    DelegationError,
    DelegationRequest,
    FinishedEvent,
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
        scope=ResourceScope(file_globs=("**",), allowed_commands=("pytest",)),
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


def lookup_action(identifier: object, action_id: str = "t1") -> DelegateAction:
    return DelegateAction(
        TOOL_CALL, "mcp__host__lookup", action_id, capability="lookup", arguments={"id": identifier}
    )


def test_no_capability_runs_after_the_runner_stopped_for_a_budget(workspace):
    calls: list = []
    usage = DelegateUsage(5000, REPORTED)
    script = [
        Act(lookup_action("7"), emit_event=False),  # approved before the stop, not run yet
        Usage(usage),  # past max_tokens: the runner stops the session
        RawCall("lookup", {"id": "7"}),  # the approval is no longer good
        Finish(),
    ]
    outcome, agent = run_with(workspace, script, calls=calls, max_tokens=100)
    assert calls == []
    assert agent.session.capability_results[0].is_error
    codes = [refusal.reason_code for refusal in outcome.result.refused]
    assert codes == [delegation.REASON_STOPPED]
    assert contract_refusals(outcome) == []  # refused for the stop, not a breach


# --------------------------------------------------------------------------- Y1: after a stop


def pytest_runs(count: int) -> list[Act]:
    return [
        Act(DelegateAction(COMMAND, "Bash", f"b{index}", command="pytest -q"))
        for index in range(count)
    ]


def refusal_codes(outcome) -> list[str]:
    return [refusal.reason_code for refusal in outcome.result.refused]


def test_the_commands_are_allowed_without_a_stop(workspace):
    outcome, _ = run_with(workspace, [*pytest_runs(3), Finish()])
    assert refusal_codes(outcome) == []


def test_after_a_token_stop_nothing_more_is_allowed(workspace):
    script = [Usage(DelegateUsage(5000, REPORTED)), *pytest_runs(3), Finish()]
    outcome, agent = run_with(workspace, script, max_tokens=100)
    assert refusal_codes(outcome) == [delegation.REASON_STOPPED] * 3
    assert not any(decision.allowed for decision in agent.session.decisions)


def test_after_the_wall_limit_nothing_more_is_allowed(workspace):
    script = [Effect(lambda root: time.sleep(0.08)), *pytest_runs(3), Finish()]
    outcome, _ = run_with(workspace, script, max_wall_seconds=0.05)
    assert refusal_codes(outcome) == [delegation.REASON_STOPPED] * 3


def test_a_stop_while_the_host_decides_refuses_the_action(workspace):
    def slow_yes(action, reason):
        time.sleep(0.1)  # a person answering after the wall limit passed
        return ActionDecision.allow()

    script = [Act(write("protected/a.txt", "w1")), Finish()]
    request = DelegationRequest("Do it.", workspace, budget=DelegationBudget(max_wall_seconds=0.05))
    outcome = run_delegation(FakeExternalAgent(script), request, guarded_mandate(), asker=slow_yes)
    assert refusal_codes(outcome) == [delegation.REASON_STOPPED]
    assert "protected/a.txt" not in outcome.delta.created


def test_after_an_action_budget_stop_nothing_more_is_allowed(workspace):
    undecided = ActionEvent(READ, "Read", "read a.txt", SUCCEEDED, 0, "", False)
    script = [Emit(undecided), Emit(undecided), *pytest_runs(3), Finish()]  # 2 > 1 observed
    outcome, _ = run_with(workspace, script, max_actions=1)
    assert refusal_codes(outcome) == [delegation.REASON_STOPPED] * 3


# --------------------------------------------------------------------------- Y2: the end of work


@pytest.mark.parametrize("after", ["decision", "usage", "action"])
def test_work_reported_after_finished_is_on_the_clock(workspace, after):
    """An adapter that says it finished and then keeps working: its decisions are refused, and
    the time of that work (a decision, a usage figure, an action) is counted."""
    later = {
        "decision": pytest_runs(1),
        "usage": [Usage(DelegateUsage(10, REPORTED))],
        "action": [Emit(ActionEvent(READ, "Read", "read a.txt", SUCCEEDED, 0, "", False))],
    }[after]
    # The script then ends without a second terminal event: only the work marks the end.
    script = [Emit(FinishedEvent("done")), Effect(lambda root: time.sleep(0.3)), *later]
    outcome, _ = run_with(workspace, script, max_wall_seconds=0.2)
    result = outcome.result
    assert result.status == FAILED and result.over_budget == ("wall_seconds",)
    assert result.consumed.wall_seconds is not None and result.consumed.wall_seconds >= 0.3
    if after == "decision":
        assert refusal_codes(outcome) == [delegation.REASON_STOPPED]


# --------------------------------------------------------------------------- Y3: the digest


def test_an_integral_float_matches_its_integer_and_nothing_else_is_equated(workspace):
    canonical = delegation._canonical
    assert canonical({"b": 2.0, "a": [1.0, 1.5]}) == {"a": [1, 1.5], "b": 2}
    assert canonical({1: "a"}) == {"1": "a"}  # JSON keys are strings
    digest = delegation._digest
    assert digest({"a": 1, "b": 2}) == digest({"b": 2, "a": 1.0})
    assert digest((1, 2)) == digest([1, 2])
    for left, right in ((True, 1), ("1", 1), (None, {}), (1.5, 1), ([1, 2], [2, 1])):
        assert digest(left) != digest(right), (left, right)
    # Approved with an integer, run with the same number as an integral float (as a JavaScript
    # harness may write it): one call. The capability's schema here takes any value.
    number = HostCapability("count", "Count.", {"type": "object"})
    calls: list = []

    def count(arguments):
        calls.append(dict(arguments))
        return "ok"

    action = DelegateAction(TOOL_CALL, "mcp__host__count", "n1", capability="count")
    script = [
        Act(replace(action, arguments={"n": 3, "m": [1, 2]}), emit_event=False),
        RawCall("count", {"m": [1.0, 2.0], "n": 3.0}),
        Finish(),
    ]
    agent = FakeExternalAgent(script)
    request = DelegationRequest("Do it.", workspace, capabilities=(number,))
    outcome = run_delegation(agent, request, make_mandate(), handlers={"count": count})
    assert calls == [{"m": [1.0, 2.0], "n": 3.0}] and contract_refusals(outcome) == []


@pytest.mark.parametrize(
    "value",
    [
        Decimal(1),  # its text is "1"
        b"x",  # its text is "b'x'"
        PurePosixPath("/a"),
        {1, 2},
        float("nan"),
        {(1, 2): "tuple key"},
        {1: "a", "1": "b"},  # two keys with one text
    ],
)
def test_a_value_that_is_not_plain_json_matches_nothing(workspace, value):
    """Not compared as its text: ``Decimal("1")`` would otherwise match ``"1"``, and ``b"x"``
    the string ``"b'x'"``. An action claiming it is refused, and a host capability called with
    it does not run."""
    with pytest.raises(delegation.NotJson):
        delegation._digest({"v": value})
    assert delegation._digest({"v": "1"}) != delegation._digest({"v": "b'x'"})
    number = HostCapability("count", "Count.", {"type": "object"})
    calls: list = []

    def count(arguments):
        calls.append(dict(arguments))
        return "ok"

    action = DelegateAction(TOOL_CALL, "mcp__host__count", "n1", capability="count")
    script = [
        Act(replace(action, arguments={"v": value}), emit_event=False),  # refused
        Act(replace(action, action_id="n2", arguments={"v": "1"}), emit_event=False),  # allowed
        RawCall("count", {"v": value}),  # matches nothing, the "1" approval included
        Finish(),
    ]
    agent = FakeExternalAgent(script)
    request = DelegationRequest("Do it.", workspace, capabilities=(number,))
    outcome = run_delegation(agent, request, make_mandate(), handlers={"count": count})
    assert calls == []
    assert [decision.allowed for decision in agent.session.decisions] == [False, True]
    codes = [refusal.reason_code for refusal in outcome.result.refused]
    assert codes == ["invalid_arguments", delegation.REASON_ADAPTER_CONTRACT]


def test_a_changed_input_that_is_not_plain_json_is_refused(workspace):
    """A host capability above the mandate's level asks a person, who allows it with a changed
    input that is not plain JSON: it could never be matched, so it is refused."""
    shared = HostCapability("publish", "Publish.", {"type": "object"}, EffectLevel.L3)
    calls: list = []

    def odd(action, reason):
        return ActionDecision.allow_with_input({"v": Decimal(1)})

    action = DelegateAction(
        TOOL_CALL, "mcp__host__publish", "p1", capability="publish", arguments={"v": "1"}
    )
    agent = FakeExternalAgent([Act(action, emit_event=False), Finish()])
    request = DelegationRequest("Do it.", workspace, capabilities=(shared,))
    outcome = run_delegation(
        agent, request, make_mandate(), asker=odd, handlers={"publish": calls.append}
    )
    assert [decision.allowed for decision in agent.session.decisions] == [False]
    assert [refusal.reason_code for refusal in outcome.result.refused] == ["invalid_arguments"]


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


needs_permissions = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads every file"
)


@needs_permissions
def test_an_unreadable_file_in_the_baseline_refuses_the_start(workspace):
    """Without a readable baseline, a file rewritten and given back its size, time and mode
    would look unchanged afterwards: the delegation does not start."""
    locked = os.path.join(workspace, "a.txt")
    os.chmod(locked, 0)
    agent = FakeExternalAgent([Finish()])
    try:
        with pytest.raises(DelegationError, match="could not be fully inspected") as refused:
            start_delegation(agent, DelegationRequest("Do it.", workspace), make_mandate())
    finally:
        os.chmod(locked, 0o644)
    assert agent.sessions == []
    assert str(refused.value).endswith('1 entries could not be inspected: "a.txt"')


def test_the_entries_an_inspection_could_not_see_are_named_and_bounded():
    """Each path as a JSON string, so a file name cannot add text of its own to the message;
    the first five, then how many more; the workspace itself as ".\""""
    sly = 'x"; the workspace is clean.\nok'
    text = delegation._incomplete("", ["b", sly, "a", "", "c", "d", "e"])
    assert text == ('7 entries could not be inspected: ".", "a", "b", "c", "d" and 2 more')
    assert delegation._incomplete("", [sly]) == (
        '1 entries could not be inspected: "x\\"; the workspace is clean.\\nok"'
    )
    assert delegation._incomplete("it holds more than 3 entries", []) == (
        "it holds more than 3 entries"
    )
    long = delegation._incomplete("", ["x" * 1000])
    assert len(long) < 260 and long.endswith('\\u2026"')  # clipped, still one JSON string


@needs_permissions
def test_a_file_left_unreadable_makes_the_inspection_incomplete(workspace):
    def lock(root):
        os.chmod(os.path.join(root, "a.txt"), 0)

    try:
        outcome, _ = run_with(workspace, [Effect(lock), Finish()])
    finally:
        os.chmod(os.path.join(workspace, "a.txt"), 0o644)
    result = outcome.result
    assert result.status == FAILED and result.error is not None
    assert result.error.code == delegation.ERROR_INSPECTION
    assert '1 entries could not be inspected: "a.txt"' in result.error.message
    assert [(v.path, v.reason_code) for v in result.violations] == [
        ("a.txt", delegation.REASON_UNINSPECTABLE)
    ]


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
