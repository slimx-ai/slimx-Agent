"""What an adapter or the host's asker hands the runner is copied once, where it crosses, and never
read through their reference again: a host capability runs with the arguments that were checked
and digested; an ask is recorded and counted with the claims that were decided; a changed input is
handed on as decided; and an emitted event, a usage figure or a result's structured output stays
as recorded however its holder changes it later. Each race is made deterministic: the change runs
on another thread at a hook in the window, and the hook waits for it. The commit that adds this
counts how many failed before it; new names are reached through the module."""

from __future__ import annotations

import threading
from collections.abc import Iterator, Mapping
from decimal import Decimal
from types import MappingProxyType
from typing import ClassVar

import pytest

from slimx_agent import delegation
from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import (
    COMPLETED,
    CONTROL_ENVIRONMENT_ONLY,
    FILE_CHANGE,
    REPORTED,
    TOOL_CALL,
    ActionDecision,
    ActionEvent,
    DecisionEvent,
    DelegateAction,
    DelegateUsage,
    DelegationBudget,
    DelegationRequest,
    FinishedEvent,
    HostCapability,
    UsageEvent,
    start_delegation,
)
from slimx_agent.mandate import Budgets, Mandate, ResourceScope
from tests._fake_delegate import Act, Call, Effect, Emit, FakeExternalAgent, Finish, RawCall

PUBLISH = HostCapability(
    "publish",
    "Publish a record.",
    {
        "type": "object",
        "properties": {"id": {"type": "string"}},
        "required": ["id"],
        "additionalProperties": False,
    },
    EffectLevel.L3,  # above the mandate's level: a person is asked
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
    root.mkdir()
    (root / "a.txt").write_text("a\n")
    return str(root.resolve())


def allow(action, reason):
    return ActionDecision.allow()


def start(workspace, script, *, asker=allow, calls=None, on_event=None, agent=None, **budget):
    seen = [] if calls is None else calls

    def publish(arguments):
        seen.append(dict(arguments))  # what the handler was given, as it was when it ran
        return "published"

    agent = agent or FakeExternalAgent(script)
    request = DelegationRequest(
        "Do it.", workspace, capabilities=(PUBLISH,), budget=DelegationBudget(**budget)
    )
    run = start_delegation(
        agent,
        request,
        make_mandate(),
        asker=asker,
        handlers={"publish": publish},
        on_event=on_event,
    )
    return run, agent


def on_another_thread(change) -> None:
    """Run ``change`` on another thread and wait for it: an adapter's thread changing its own
    mapping at exactly this moment, without depending on timing."""
    thread = threading.Thread(target=change)
    thread.start()
    thread.join()


def contract_refusals(outcome):
    code = delegation.REASON_ADAPTER_CONTRACT
    return [refusal for refusal in outcome.result.refused if refusal.reason_code == code]


# --------------------------------------------------------------------------- invoke


@pytest.mark.parametrize("window", ["after_the_schema_check", "after_the_grant_is_taken"])
def test_a_capability_runs_with_the_arguments_that_were_checked(workspace, monkeypatch, window):
    """The adapter keeps the mapping it passed to ``invoke`` and changes it on another thread
    once the call was checked (schema, then approval): the handler still gets the values that
    were checked, and the grant is taken for them."""
    arguments = {"id": "7"}

    def change():
        arguments["id"] = 8  # no longer a string: the schema would refuse it
        arguments["extra"] = "x"  # not an accepted argument either

    if window == "after_the_schema_check":
        real = delegation.schema_error
        checks: list[str] = []

        def checked(schema, value, where):
            problem = real(schema, value, where)
            checks.append(where)
            if len(checks) == 2:  # the policy's check when asked, then invoke's own
                on_another_thread(change)
            return problem

        monkeypatch.setattr(delegation, "schema_error", checked)
    else:

        def taken(self, name, value):
            object.__setattr__(self, name, value)
            if name == "invoked" and value:
                on_another_thread(change)

        monkeypatch.setattr(delegation._Approval, "__setattr__", taken)
    calls: list = []
    run, agent = start(workspace, [Call("publish", arguments), Finish()], calls=calls)
    outcome = run.wait()
    assert calls == [{"id": "7"}]
    assert [result.is_error for result in agent.session.capability_results] == [False]
    assert contract_refusals(outcome) == []


def test_arguments_that_are_not_a_mapping_are_a_breach(workspace):
    calls: list = []
    run, _agent = start(workspace, [RawCall("publish", ["id", "7"]), Finish()], calls=calls)
    outcome = run.wait()
    assert calls == []
    (refusal,) = contract_refusals(outcome)
    assert "with arguments not plain JSON" in refusal.reason


def test_a_capability_name_that_is_not_text_is_not_offered(workspace):
    run, agent = start(workspace, [RawCall(7, {"id": "7"}), Finish()])
    run.wait()
    (result,) = agent.session.capability_results
    assert result.is_error and "not offered" in result.text


# --------------------------------------------------------------------------- an ask


def test_an_ask_is_recorded_with_the_arguments_that_were_decided(workspace, monkeypatch):
    """The adapter changes the mapping it asked with right after the host decided: the approval
    is recorded for the decided values, so a call with the changed ones does not run and one
    with the decided ones does."""
    arguments = {"id": "7"}
    real = delegation.DelegatePolicy.judge

    def judged(self, action):
        decided = real(self, action)
        on_another_thread(lambda: arguments.__setitem__("id", "8"))
        return decided

    monkeypatch.setattr(delegation.DelegatePolicy, "judge", judged)
    calls: list = []
    script = [Call("publish", arguments), RawCall("publish", {"id": "7"}), Finish()]
    run, _agent = start(workspace, script, calls=calls)
    outcome = run.wait()
    assert calls == [{"id": "7"}]  # the decided values ran; the changed ones did not
    (refusal,) = contract_refusals(outcome)
    assert "without an approval" in refusal.reason
    (grant,) = run._grants
    assert grant.arguments == delegation._digest({"id": "7"})


def test_the_asker_changing_what_it_was_handed_changes_no_record(workspace):
    """The host's asker is handed a copy of its own: changing its arguments decides nothing
    about the arguments the adapter asked with, which are the ones approved."""

    def meddling(action, reason):
        action.arguments["id"] = "8"
        return ActionDecision.allow()

    arguments = {"id": "7"}
    calls: list = []
    run, _agent = start(
        workspace, [Call("publish", arguments), Finish()], asker=meddling, calls=calls
    )
    outcome = run.wait()
    assert arguments == {"id": "7"}
    assert calls == [{"id": "7"}] and contract_refusals(outcome) == []


def test_an_asks_claims_are_recorded_as_they_were_decided(workspace, monkeypatch):
    """The adapter passes its paths as a list and changes it after the decision: the decision
    is recorded, and summarised, with the path that was decided."""
    first, second = f"{workspace}/b.txt", f"{workspace}/c.txt"
    writes = [first]
    real = delegation.DelegatePolicy.judge

    def judged(self, action):
        decided = real(self, action)
        on_another_thread(lambda: writes.__setitem__(0, second))
        return decided

    monkeypatch.setattr(delegation.DelegatePolicy, "judge", judged)
    action = DelegateAction(FILE_CHANGE, "Write", "w1", writes=writes)
    run, _agent = start(workspace, [Act(action, emit_event=False, absolute=False), Finish()])
    outcome = run.wait()
    (decision,) = [record.event for record in outcome.events if record.event.type == "decision"]
    assert isinstance(decision, DecisionEvent) and decision.allowed
    assert decision.summary == f"change {first}"
    (approval,) = run._approved["w1"]
    held = DelegateAction(FILE_CHANGE, "Write", "w1", writes=(first,))
    assert approval.digest == delegation._action_digest(held)


def test_claims_that_are_not_a_list_are_refused(workspace):
    action = DelegateAction(delegation.READ, "Read", "r1", reads=None)

    def ask(root):
        agent.session.decisions.append(agent.session.decide(action))

    agent = FakeExternalAgent([Effect(ask), Finish()])
    run, _ = start(workspace, [], agent=agent)
    outcome = run.wait()
    assert [decision.allowed for decision in agent.session.decisions] == [False]
    assert [refusal.reason_code for refusal in outcome.result.refused] == ["invalid_arguments"]
    assert outcome.result.refused[0].summary == "read: Read"


def test_a_changed_input_is_handed_on_as_it_was_decided(workspace):
    """The asker allows with a changed input it keeps, and changes it afterwards: the adapter
    holds the decided values, and the approval is for them."""
    changed = {"id": "8"}

    def redirect(action, reason):
        return ActionDecision(True, "", delegation.REASON_ALLOWED, changed)

    action = DelegateAction(
        TOOL_CALL, "mcp__host__publish", "p1", capability="publish", arguments={"id": "7"}
    )
    run, agent = start(workspace, [Act(action, emit_event=False), Finish()], asker=redirect)
    run.wait()
    changed["id"] = "9"
    (decision,) = agent.session.decisions
    assert decision.allowed and decision.updated_input == {"id": "8"}
    (grant,) = run._grants
    assert grant.arguments == delegation._digest({"id": "8"})


def test_the_adapter_changing_its_schemas_changes_no_check(workspace):
    """The adapter is handed copies of the host capabilities' schemas: one that loosens its
    own copy (adapting it to its SDK in place, say) loosens nothing the runner checks."""

    def loosen(root):
        (capability,) = agent.session.request.capabilities
        capability.input_schema["properties"]["id"]["type"] = "integer"

    calls: list = []
    agent = FakeExternalAgent([Effect(loosen), Call("publish", {"id": 7}), Finish()])
    run, _ = start(workspace, [], calls=calls, agent=agent)
    outcome = run.wait()
    assert calls == []
    assert [refusal.reason_code for refusal in outcome.result.refused] == ["invalid_arguments"]
    assert PUBLISH.input_schema["properties"]["id"]["type"] == "string"


def test_schemas_must_be_plain_json(workspace):
    with pytest.raises(ValueError, match="not plain JSON"):
        HostCapability("odd", "Odd.", {"type": "object", "enum": [Decimal(1)]})
    with pytest.raises(ValueError, match="output_schema"):
        DelegationRequest("Do it.", workspace, output_schema={"type": {1, 2}})
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    request = DelegationRequest("Do it.", workspace, output_schema=schema)
    handed = delegation._handed(request)
    assert handed.output_schema == schema and handed.output_schema is not schema


# --------------------------------------------------------------------------- events and results


def test_an_emitted_event_changed_afterwards_leaves_the_log_unchanged(workspace):
    answer = {"ids": [1, 2], "name": "Ada"}
    seen: list = []
    run, _agent = start(workspace, [Finish("done", structured_output=answer)], on_event=seen.append)
    outcome = run.wait()
    answer["ids"].append(3)
    answer["name"] = "Bob"
    logged = [record.event for record in outcome.events if isinstance(record.event, FinishedEvent)]
    delivered = [record.event for record in seen if isinstance(record.event, FinishedEvent)]
    assert [event.structured_output for event in logged] == [{"ids": [1, 2], "name": "Ada"}]
    assert [event.structured_output for event in delivered] == [{"ids": [1, 2], "name": "Ada"}]
    assert outcome.result.structured_output == {"ids": [1, 2], "name": "Ada"}


def test_a_structured_output_that_is_not_plain_json_is_dropped(workspace):
    run, _agent = start(workspace, [Finish("done", structured_output={"ids": {1, 2}})])
    outcome = run.wait()
    (finished,) = [r.event for r in outcome.events if isinstance(r.event, FinishedEvent)]
    assert finished.structured_output is None and outcome.result.structured_output is None
    reasons = [refusal.reason for refusal in contract_refusals(outcome)]
    assert len(reasons) == 2 and all("not plain JSON" in reason for reason in reasons)
    assert outcome.result.control == CONTROL_ENVIRONMENT_ONLY


class Drifting(DelegateUsage):
    """A usage whose tokens figure is read from a cell the adapter keeps changing."""

    cell: ClassVar[dict[str, int]] = {"tokens": 5}

    def __getattribute__(self, name):
        if name == "tokens":
            return Drifting.cell["tokens"]
        return super().__getattribute__(name)


def test_a_usage_is_recorded_as_it_was_judged(workspace):
    """The token budget is judged on the figure the usage carried when it was emitted. The
    same figure is what is recorded, and what stands in (as a lower bound) for a result that
    carries no usage: the adapter changing it later changes neither."""
    Drifting.cell["tokens"] = 5
    script = [
        Emit(UsageEvent(Drifting(5, REPORTED))),
        Effect(lambda root: Drifting.cell.__setitem__("tokens", 50)),
        Finish(),
    ]
    run, _agent = start(workspace, script, max_tokens=10)
    outcome = run.wait()
    Drifting.cell["tokens"] = 500
    (usage,) = [r.event.usage for r in outcome.events if isinstance(r.event, UsageEvent)]
    assert type(usage) is DelegateUsage and usage.tokens == 5
    assert outcome.result.status == COMPLETED
    assert outcome.result.usage == DelegateUsage(5, delegation.LOWER_BOUND)
    assert outcome.result.unenforced_budgets == ("tokens",)


def test_an_event_field_that_is_not_text_is_recorded_as_text(workspace):
    """An action event whose kind is a list (no field of an event is one) is recorded with its
    text: it cannot change afterwards, and the run still settles."""
    kind = ["read"]
    script = [Emit(ActionEvent(kind, "Read", "looked")), Finish()]
    run, _agent = start(workspace, script)
    outcome = run.wait()
    kind.append("write")
    (event,) = [r.event for r in outcome.events if isinstance(r.event, ActionEvent)]
    assert event.kind == "['read']" and outcome.result.actions == {"['read']": 1}


# --------------------------------------------------------------------------- the copy itself


class Text(str):
    pass


class Number(int):
    pass


class Real(float):
    pass


class Unreadable(Mapping):
    def __getitem__(self, key):
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        raise RuntimeError("changed while it was read")

    def __len__(self) -> int:
        return 1


def nested(depth: int) -> list:
    value: list = []
    for _ in range(depth):
        value = [value]
    return value


def test_the_copy_is_exact_and_shares_nothing():
    original = {
        Text("a"): [Number(1), Real(1.5), (True, None)],
        "b": MappingProxyType({"c": "d"}),
        2: "two",
    }
    copied = delegation._json_copy(original)
    assert copied == {"a": [1, 1.5, (True, None)], "b": {"c": "d"}, 2: "two"}
    assert [type(key) for key in copied] == [str, str, int]
    assert [type(item) for item in copied["a"]] == [int, float, tuple]
    assert type(copied["b"]) is dict and copied["a"] is not original[Text("a")]
    assert delegation._digest(copied) == delegation._digest(original)
    other = nested(1)
    assert delegation._exact(other) is other  # what is not text or a number is left as it is


@pytest.mark.parametrize(
    "value",
    [
        float("inf"),
        {True: "a boolean key"},
        {(1, 2): "a tuple key"},
        {1: "a", "1": "b"},
        {1, 2},
        Unreadable(),
        nested(101),
    ],
)
def test_what_is_not_plain_json_is_not_copied(value):
    with pytest.raises(delegation.NotJson):
        delegation._json_copy(value)


def test_a_cycle_is_not_plain_json():
    looped: dict = {}
    looped["self"] = looped
    with pytest.raises(delegation.NotJson):
        delegation._json_copy(looped)
    assert delegation._json_copy(nested(99)) == nested(99)


def test_an_action_that_is_not_plain_json_is_recorded_by_its_text():
    action = DelegateAction(
        TOOL_CALL, "mcp__host__publish", "p1", capability="publish", arguments={"v": {1}}
    )
    with pytest.raises(delegation.NotJson):
        delegation._held_action(action)
    stand_in = delegation._stand_in(action)
    assert stand_in == DelegateAction(TOOL_CALL, "mcp__host__publish", "p1", capability="publish")
    odd = DelegateAction(["read"], 7, "r1")
    assert delegation._stand_in(odd) == DelegateAction("", "", "r1")
