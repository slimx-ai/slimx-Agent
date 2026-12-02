"""The delegation contract and its runner, against a scripted external agent (no harness)."""

from __future__ import annotations

import json
import os
import threading
import time

import pytest

from slimx_agent.actions import EffectLevel
from slimx_agent.delegation import (
    APPROVALS_ESCALATIONS_ONLY,
    APPROVALS_NONE,
    APPROVALS_PER_ACTION,
    ASK_PREFIX,
    COMMAND,
    COMPLETED,
    CONTROL_ENVIRONMENT_ONLY,
    CONTROL_ESCALATIONS_ONLY,
    CONTROL_PER_ACTION,
    DEFAULT_ENV_ALLOWLIST,
    ERROR_BUDGET,
    ERROR_DID_NOT_STOP,
    ERROR_INTERNAL,
    ERROR_POLICY_VIOLATION,
    ERROR_START,
    ESTIMATED,
    FAILED,
    FILE_CHANGE,
    INTERNAL,
    INTERRUPTED,
    OBSERVATION_FINAL_ONLY,
    OBSERVATION_PER_ACTION,
    OTHER,
    READ,
    REASON_ACTION_BUDGET,
    REASON_ASKER_DENIED,
    REASON_CAPABILITY_NOT_OFFERED,
    REASON_HOST_ERROR,
    REASON_NOT_CANONICAL,
    REASON_OUTSIDE_WORKSPACE,
    REASON_RELATIVE_PATH,
    REASON_SPECIAL_FILE,
    REASON_SUBAGENTS_REFUSED,
    REASON_SYMBOLIC_LINK,
    REASON_SYMLINK_ESCAPES,
    REASON_UNCLASSIFIED,
    REDACTED,
    REPORTED,
    SUBAGENT,
    TOOL_CALL,
    UNKNOWN,
    UNKNOWN_USAGE,
    WEB,
    ActionDecision,
    ActionEvent,
    AgentCapabilities,
    BudgetEvent,
    CapabilityResult,
    Consumption,
    ContextReference,
    DecisionEvent,
    DelegateAction,
    DelegatePolicy,
    DelegateUsage,
    DelegationBudget,
    DelegationError,
    DelegationRequest,
    DelegationResult,
    DelegationUnsupported,
    FailedEvent,
    FileChange,
    FileState,
    GuidanceEvent,
    GuidanceRefused,
    HostCapability,
    ProgressEvent,
    RemainingBudget,
    WorkspaceDelta,
    authority_summary,
    delegation_environment,
    effective_budget,
    path_inside,
    redact,
    remaining_after,
    run_delegation,
    snapshot_workspace,
    start_delegation,
    workspace_delta,
)
from slimx_agent.mandate import (
    REASON_ABOVE_LEVEL,
    REASON_COMMAND_NOT_IN_SCOPE,
    REASON_DESTINATION_NOT_IN_SCOPE,
    REASON_EVERY_ACTION,
    REASON_HARD_GATE,
    REASON_INVALID_ARGUMENTS,
    REASON_OUT_OF_SCOPE,
    REASON_PROTECTED_PATH,
    Budgets,
    Mandate,
    ResourceScope,
)
from tests._fake_delegate import (
    Act,
    Block,
    Call,
    Fail,
    FakeExternalAgent,
    Finish,
    Progress,
    Sneak,
    Usage,
)


def make_mandate(
    *,
    auto_level: EffectLevel | None = EffectLevel.L2,
    budgets: Budgets | None = None,
    **scope: tuple[str, ...],
) -> Mandate:
    fields: dict[str, tuple[str, ...]] = {
        "file_globs": ("**",),
        "protected_paths": ("**/.git", "**/.env*"),
        "allowed_commands": ("pytest", "python -m pytest"),
        "destinations": (),
    }
    fields.update(scope)
    return Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=auto_level,
        grants=frozenset(),
        scope=ResourceScope(**fields),
        budgets=budgets or Budgets(),
    )


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("print('hi')\n")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n")
    return str(root.resolve())


def request_for(workspace: str, **kwargs) -> DelegationRequest:
    return DelegationRequest("Add a greeting function and its test.", workspace, **kwargs)


def write(path: str, action_id: str = "w1") -> DelegateAction:
    return DelegateAction(FILE_CHANGE, "Write", action_id, writes=(path,))


def read(path: str, action_id: str = "r1") -> DelegateAction:
    return DelegateAction(READ, "Read", action_id, reads=(path,))


def command(line: str, action_id: str = "c1") -> DelegateAction:
    return DelegateAction(COMMAND, "Bash", action_id, command=line)


def events_of(outcome, kind):
    return [record.event for record in outcome.events if isinstance(record.event, kind)]


# --------------------------------------------------------------------------- truth labels


@pytest.mark.parametrize(
    ("approvals", "action_events", "control", "observation"),
    [
        (APPROVALS_PER_ACTION, True, CONTROL_PER_ACTION, OBSERVATION_PER_ACTION),
        (APPROVALS_PER_ACTION, False, CONTROL_PER_ACTION, OBSERVATION_FINAL_ONLY),
        (APPROVALS_ESCALATIONS_ONLY, True, CONTROL_ESCALATIONS_ONLY, OBSERVATION_PER_ACTION),
        (APPROVALS_ESCALATIONS_ONLY, False, CONTROL_ESCALATIONS_ONLY, OBSERVATION_FINAL_ONLY),
        (APPROVALS_NONE, True, CONTROL_ENVIRONMENT_ONLY, OBSERVATION_PER_ACTION),
        (APPROVALS_NONE, False, CONTROL_ENVIRONMENT_ONLY, OBSERVATION_FINAL_ONLY),
    ],
)
def test_truth_labels_follow_each_capability_combination(
    workspace, approvals, action_events, control, observation
):
    capabilities = AgentCapabilities(approvals=approvals, action_events=action_events)
    agent = FakeExternalAgent(
        [Act(write("src/new.py"), emit_event=action_events), Finish()],
        capabilities=capabilities,
    )
    outcome = run_delegation(agent, request_for(workspace), make_mandate())
    assert outcome.result.status == COMPLETED
    assert (outcome.result.control, outcome.result.observation) == (control, observation)
    assert outcome.delta.created == ("src/new.py",)


def test_an_adapter_can_never_claim_more_than_its_capabilities(workspace):
    agent = FakeExternalAgent(
        [Finish()],
        capabilities=AgentCapabilities(approvals=APPROVALS_NONE),
        claimed_control=CONTROL_PER_ACTION,
        claimed_observation=OBSERVATION_PER_ACTION,
    )
    result = run_delegation(agent, request_for(workspace), make_mandate()).result
    assert (result.control, result.observation) == (
        CONTROL_ENVIRONMENT_ONLY,
        OBSERVATION_FINAL_ONLY,
    )


def test_per_action_control_is_withdrawn_when_an_observed_action_was_never_decided(workspace):
    capabilities = AgentCapabilities(approvals=APPROVALS_PER_ACTION, action_events=True)
    every = FakeExternalAgent(
        [Act(write("src/a.py", "w1")), Act(command("pytest", "c1")), Finish()],
        capabilities=capabilities,
    )
    result = run_delegation(every, request_for(workspace), make_mandate()).result
    assert result.control == CONTROL_PER_ACTION  # every observed action was decided first

    # The adapter itself reports an action that did not pass the host's decision.
    honest = FakeExternalAgent(
        [Act(write("src/a.py", "w1")), Act(write("src/c.py", "w3"), decided_claim=False), Finish()],
        capabilities=capabilities,
    )
    assert run_delegation(honest, request_for(workspace), make_mandate()).result.control == (
        CONTROL_ENVIRONMENT_ONLY
    )

    # An adapter's claim is not proof: an action the runner cannot match to one of its own
    # decisions (here, one with no identity) withdraws the claim too.
    unmatched = FakeExternalAgent(
        [Act(write("src/d.py", ""), decided_claim=True), Finish()], capabilities=capabilities
    )
    assert run_delegation(unmatched, request_for(workspace), make_mandate()).result.control == (
        CONTROL_ENVIRONMENT_ONLY
    )


# --------------------------------------------------------------------------- the policy


def test_reads_outside_the_workspace_are_denied_whatever_the_write_scope(workspace, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n")
    os.symlink(str(outside), os.path.join(workspace, "src", "link.txt"))
    os.symlink(str(tmp_path), os.path.join(workspace, "up"))
    policy = DelegatePolicy(make_mandate(file_globs=("**",)), workspace)
    for path, code in [
        ("/etc/passwd", REASON_OUTSIDE_WORKSPACE),
        (str(outside), REASON_OUTSIDE_WORKSPACE),
        (workspace + "x/a.py", REASON_OUTSIDE_WORKSPACE),
        ("../outside.txt", REASON_RELATIVE_PATH),
        ("src/app.py", REASON_RELATIVE_PATH),
        (workspace + "/../outside.txt", REASON_NOT_CANONICAL),
        (workspace + "/src/link.txt", REASON_SYMBOLIC_LINK),
        (workspace + "/up/outside.txt", REASON_SYMBOLIC_LINK),
    ]:
        decision = policy.decide(read(path))
        assert not decision.allowed and decision.reason_code == code, path
    for path in (workspace + "/src/app.py", workspace, workspace + "/src/**/*.py"):
        assert policy.decide(read(path)).allowed, path
    assert not policy.decide(DelegateAction(READ, "Read")).allowed  # no path: unclassified


def test_reads_outside_are_refused_and_reported_in_a_run(workspace):
    agent = FakeExternalAgent([Act(read("/etc/passwd")), Finish()])
    result = run_delegation(agent, request_for(workspace), make_mandate()).result
    assert result.status == COMPLETED
    (refusal,) = result.refused
    assert refusal.kind == READ and refusal.reason_code == REASON_OUTSIDE_WORKSPACE
    assert result.actions == {}


def test_a_write_outside_scope_is_denied_and_reported(workspace):
    mandate = make_mandate(file_globs=("src/**",))
    agent = FakeExternalAgent(
        [Act(write("docs/notes.md")), Act(write("src/ok.py", "w2")), Finish()]
    )
    outcome = run_delegation(agent, request_for(workspace), mandate)
    (refusal,) = outcome.result.refused
    assert refusal.reason_code == REASON_OUT_OF_SCOPE
    assert refusal.reason.startswith(ASK_PREFIX)
    assert not os.path.exists(os.path.join(workspace, "docs", "notes.md"))
    assert outcome.delta.created == ("src/ok.py",)
    assert outcome.result.status == COMPLETED and outcome.result.violations == ()
    decisions = events_of(outcome, DecisionEvent)
    assert [event.allowed for event in decisions] == [False, True]
    assert agent.session.decisions[0].reason.startswith(ASK_PREFIX)  # what the delegate reads


@pytest.mark.parametrize("path", [".git/config", ".git/hooks/pre-commit", ".env", "app/.env.local"])
def test_protected_paths_are_denied(workspace, path):
    decision = DelegatePolicy(make_mandate(), workspace).decide(write(f"{workspace}/{path}"))
    assert not decision.allowed and decision.reason_code == REASON_PROTECTED_PATH


@pytest.mark.parametrize(
    "suffix", ["/src/./a.py", "/src//a.py", "/src/a.py ", "/src\\a.py", "/src/", "/a/../b.py"]
)
def test_non_canonical_paths_are_denied(workspace, suffix):
    policy = DelegatePolicy(make_mandate(), workspace)
    for action in (write(workspace + suffix), read(workspace + suffix)):
        decision = policy.decide(action)
        assert not decision.allowed and decision.reason_code == REASON_NOT_CANONICAL, suffix
    for action in (write(""), read("")):
        assert policy.decide(action).reason_code == REASON_NOT_CANONICAL
    assert policy.decide(write(workspace)).reason_code == REASON_NOT_CANONICAL  # the root itself


def test_commands_follow_the_allowed_command_rule(workspace):
    policy = DelegatePolicy(make_mandate(), workspace)
    assert policy.decide(command("pytest -q tests")).allowed
    assert policy.decide(command("python -m pytest")).allowed
    for line in ("rm -rf /", "pytest; rm -rf /", "pytest | tee out", "curl example.com"):
        decision = policy.decide(command(line))
        assert not decision.allowed and decision.reason_code == REASON_COMMAND_NOT_IN_SCOPE, line
    anything = DelegatePolicy(make_mandate(allowed_commands=("*",)), workspace)
    assert anything.decide(command("make && ./run.sh | tee log")).allowed
    nothing = DelegatePolicy(make_mandate(allowed_commands=()), workspace)
    assert not nothing.decide(command("pytest")).allowed
    assert not policy.decide(DelegateAction(COMMAND, "Bash")).allowed  # no command line


def test_destinations_follow_the_scope(workspace):
    policy = DelegatePolicy(make_mandate(destinations=("docs.python.org",)), workspace)
    allowed = DelegateAction(WEB, "WebFetch", "f1", destinations=("docs.python.org",))
    other = DelegateAction(WEB, "WebFetch", "f2", destinations=("evil.example",))
    assert policy.decide(allowed).allowed
    assert policy.decide(other).reason_code == REASON_DESTINATION_NOT_IN_SCOPE
    assert policy.decide(DelegateAction(WEB, "WebSearch")).reason_code == REASON_UNCLASSIFIED


def test_unknown_or_unclassifiable_actions_are_denied(workspace):
    capability = HostCapability(
        "lookup",
        "Look up a record.",
        {
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
            "additionalProperties": False,
        },
    )
    policy = DelegatePolicy(make_mandate(), workspace, capabilities=[capability])
    for action, code in [
        (DelegateAction(OTHER, "Teleport"), REASON_UNCLASSIFIED),
        (DelegateAction("teleport", "Teleport"), REASON_UNCLASSIFIED),
        (DelegateAction(TOOL_CALL, "mcp__x__y"), REASON_UNCLASSIFIED),
        (DelegateAction(TOOL_CALL, "mcp__h__z", capability="other"), REASON_CAPABILITY_NOT_OFFERED),
        (
            DelegateAction(TOOL_CALL, "mcp__h__lookup", capability="lookup", arguments={"x": 1}),
            REASON_INVALID_ARGUMENTS,
        ),
    ]:
        decision = policy.decide(action)
        assert not decision.allowed and decision.reason_code == code, action
    ok = DelegateAction(TOOL_CALL, "mcp__h__lookup", capability="lookup", arguments={"id": "7"})
    assert policy.decide(ok).allowed
    assert policy.decide(DelegateAction(INTERNAL, "TodoWrite")).allowed
    assert policy.decide(DelegateAction(SUBAGENT, "Agent")).allowed
    no_agents = DelegatePolicy(make_mandate(), workspace, allow_subagents=False)
    assert no_agents.decide(DelegateAction(SUBAGENT, "Agent")).reason_code == (
        REASON_SUBAGENTS_REFUSED
    )


def test_the_level_gate_applies_to_every_kind(workspace):
    app = f"{workspace}/src/app.py"
    nothing_automatic = DelegatePolicy(make_mandate(auto_level=None), workspace)
    decision = nothing_automatic.decide(read(app))
    assert not decision.allowed and decision.reason_code == REASON_EVERY_ACTION
    reads_only = DelegatePolicy(make_mandate(auto_level=EffectLevel.L1), workspace)
    assert reads_only.decide(read(app)).allowed
    assert reads_only.decide(write(app)).reason_code == REASON_ABOVE_LEVEL
    shared = HostCapability("publish", "Publish a note.", {"type": "object"}, EffectLevel.L3)
    policy = DelegatePolicy(make_mandate(), workspace, capabilities=[shared])
    call = DelegateAction(TOOL_CALL, "mcp__h__publish", capability="publish", arguments={})
    assert policy.decide(call).reason_code == REASON_HARD_GATE


def test_an_asker_decides_asks_and_its_approvals_are_honoured_by_the_delta_check(workspace):
    seen: list[str] = []

    def asker(action: DelegateAction, reason: str) -> ActionDecision:
        seen.append(reason)
        if action.writes == (f"{workspace}/docs/ok.md",):
            return ActionDecision.allow()
        return ActionDecision.deny("not today")

    mandate = make_mandate(file_globs=("src/**",))
    agent = FakeExternalAgent([Act(write("docs/ok.md")), Act(write("docs/no.md", "w2")), Finish()])
    outcome = run_delegation(agent, request_for(workspace), mandate, asker=asker)
    assert outcome.delta.created == ("docs/ok.md",)
    assert outcome.result.status == COMPLETED and outcome.result.violations == ()
    (refusal,) = outcome.result.refused
    assert (refusal.reason_code, refusal.reason) == (REASON_ASKER_DENIED, "not today")
    assert len(seen) == 2 and "outside the files" in seen[0]

    docs = write(f"{workspace}/docs/x.md")
    silent = DelegatePolicy(mandate, workspace, asker=lambda a, r: ActionDecision.deny(""))
    assert silent.decide(docs).reason == "A person declined this action."
    broken = DelegatePolicy(mandate, workspace, asker=lambda a, r: "yes")  # type: ignore[arg-type,return-value]
    assert broken.decide(docs).reason_code == REASON_HOST_ERROR
    changed = DelegatePolicy(
        mandate, workspace, asker=lambda a, r: ActionDecision.allow_with_input({"x": 1})
    )
    assert changed.decide(docs).updated_input == {"x": 1}
    assert changed.approved_writes == frozenset()  # a changed action is not the approved one


def test_a_policy_that_raises_refuses(workspace, monkeypatch):
    policy = DelegatePolicy(make_mandate(), workspace)
    monkeypatch.setattr(policy, "_decide", lambda action, approved: 1 / 0)
    assert policy.decide(read("src/app.py")).reason_code == REASON_HOST_ERROR


def test_the_policy_refuses_a_missing_or_root_workspace(tmp_path):
    with pytest.raises(DelegationError):
        DelegatePolicy(make_mandate(), tmp_path / "missing")
    with pytest.raises(DelegationError):
        DelegatePolicy(make_mandate(), "/")


# --------------------------------------------------------------------------- the delta check


def test_a_change_made_without_asking_is_caught_by_the_delta_and_fails_the_run(workspace):
    agent = FakeExternalAgent(
        [Sneak("src/fine.py"), Sneak(".env"), Sneak("src/app.py", None), Finish("all done")]
    )
    outcome = run_delegation(agent, request_for(workspace), make_mandate())
    result = outcome.result
    assert result.status == FAILED and result.error.code == ERROR_POLICY_VIOLATION
    assert [(v.path, v.change, v.reason_code) for v in result.violations] == [
        (".env", "created", REASON_PROTECTED_PATH)
    ]
    assert outcome.delta.created == (".env", "src/fine.py")
    assert outcome.delta.deleted == ("src/app.py",)
    assert os.path.exists(os.path.join(workspace, ".env"))  # kept for inspection
    assert result.summary == "all done"


def test_the_delta_check_flags_links_special_files_and_unapproved_levels(workspace, tmp_path):
    policy = DelegatePolicy(make_mandate(), workspace)
    before = snapshot_workspace(workspace)
    os.symlink("/etc/passwd", os.path.join(workspace, "src", "abs"))
    os.symlink("../../outside", os.path.join(workspace, "src", "up"))
    os.symlink("app.py", os.path.join(workspace, "src", "inside"))
    os.mkfifo(os.path.join(workspace, "pipe"))
    delta = workspace_delta(before, snapshot_workspace(workspace))
    codes = {v.path: v.reason_code for v in policy.check_delta(delta)}
    assert codes == {
        "pipe": REASON_SPECIAL_FILE,
        "src/abs": REASON_SYMLINK_ESCAPES,
        "src/up": REASON_SYMLINK_ESCAPES,
    }
    odd = WorkspaceDelta((FileChange("src/a b ", "created", None, FileState("file", "x")),))
    assert policy.check_delta(odd)[0].reason_code == REASON_NOT_CANONICAL
    empty_link = WorkspaceDelta(
        (FileChange("src/l", "created", None, FileState("symlink", "x", target="")),)
    )
    assert policy.check_delta(empty_link)[0].reason_code == REASON_SYMLINK_ESCAPES
    low = DelegatePolicy(make_mandate(auto_level=EffectLevel.L1), workspace)
    change = WorkspaceDelta((FileChange("src/x.py", "created", None, FileState("file", "x")),))
    assert low.check_delta(change)[0].reason_code == REASON_ABOVE_LEVEL


def test_snapshots_see_modes_unreadable_files_and_unlistable_directories(workspace):
    script = os.path.join(workspace, "src", "run.sh")
    with open(script, "w") as handle:
        handle.write("echo hi\n")
    before = snapshot_workspace(workspace)
    assert before["src/run.sh"].executable is False
    assert before[".git/config"].kind == "file"
    os.chmod(script, 0o755)
    hidden = os.path.join(workspace, "hidden")
    os.mkdir(hidden)
    with open(os.path.join(hidden, "x"), "w") as handle:
        handle.write("x")
    locked = os.path.join(workspace, "src", "locked.txt")
    with open(locked, "w") as handle:
        handle.write("x")
    os.chmod(locked, 0)
    os.chmod(hidden, 0)
    try:
        after = snapshot_workspace(workspace)
    finally:
        os.chmod(hidden, 0o755)
        os.chmod(locked, 0o644)
    delta = workspace_delta(before, after)
    assert delta.modified == ("src/run.sh",)
    if os.geteuid() != 0:  # root reads everything
        assert after["hidden"].kind == "error"  # an unlistable directory: flagged by the check
        assert after["src/locked.txt"].kind == "error"  # an unreadable file is no state either
        assert after["src/locked.txt"].digest.startswith("unreadable:")
    assert json.loads(json.dumps(delta.to_dict()))["changes"][0]["path"] in {"hidden", "hidden/x"}


# --------------------------------------------------------------------------- budgets


def test_wall_clock_expiry_interrupts_the_session(workspace):
    agent = FakeExternalAgent([Progress("working"), Block(linger=0.2), Finish()])
    request = request_for(workspace, budget=DelegationBudget(max_wall_seconds=0.2))
    started = time.monotonic()
    outcome = run_delegation(agent, request, make_mandate())
    assert time.monotonic() - started < 5
    assert agent.session.interrupted.is_set()
    assert outcome.result.status == INTERRUPTED
    assert outcome.result.error.code == ERROR_BUDGET
    (stop,) = events_of(outcome, BudgetEvent)
    assert stop.limit == "wall_seconds" and stop.maximum == 0.2


def test_an_agent_without_interrupt_is_closed_at_expiry(workspace):
    capabilities = AgentCapabilities(approvals=APPROVALS_PER_ACTION, interrupt=False)
    agent = FakeExternalAgent([Block(), Finish()], capabilities=capabilities)
    request = request_for(workspace, budget=DelegationBudget(max_wall_seconds=0.1))
    outcome = run_delegation(agent, request, make_mandate())
    assert agent.session.closed.is_set() and not agent.session.interrupted.is_set()
    assert outcome.result.status == INTERRUPTED


def test_a_session_that_never_stops_is_closed_then_given_up(workspace):
    agent = FakeExternalAgent([Block(ignore_stop=True, seconds=1.0)])
    request = request_for(workspace, budget=DelegationBudget(max_wall_seconds=0.05))
    outcome = run_delegation(agent, request, make_mandate(), interrupt_grace=0.2)
    assert outcome.result.status == FAILED and outcome.result.error.code == ERROR_DID_NOT_STOP
    assert agent.session.closed.is_set()


@pytest.mark.parametrize(
    ("usage", "limit"),
    [
        (DelegateUsage(tokens=5000, tokens_basis=REPORTED), "tokens"),
        (DelegateUsage(cost=2.5, cost_basis=ESTIMATED), "cost"),
    ],
)
def test_reported_usage_over_budget_interrupts(workspace, usage, limit):
    agent = FakeExternalAgent([Usage(usage), Usage(usage), Block(), Finish()])
    request = request_for(workspace, budget=DelegationBudget(max_tokens=1000, max_cost=1.0))
    outcome = run_delegation(agent, request, make_mandate())
    assert outcome.result.status == INTERRUPTED
    (stop,) = events_of(outcome, BudgetEvent)
    assert stop.limit == limit
    assert outcome.result.usage == usage


def test_the_budget_is_capped_by_the_mandate(workspace):
    mandate = make_mandate(budgets=Budgets(max_wall_seconds=60, max_tokens=100, max_cost=0.5))
    capped = effective_budget(DelegationBudget(max_turns=3, max_wall_seconds=600), mandate)
    assert capped == DelegationBudget(  # the mandate's default max_actions (60) caps it too
        max_turns=3, max_wall_seconds=60.0, max_tokens=100, max_cost=0.5, max_actions=60
    )
    own = effective_budget(
        DelegationBudget(max_wall_seconds=5, max_tokens=10, max_cost=0.1),
        make_mandate(budgets=Budgets(max_wall_seconds=None, max_actions=None)),
    )
    assert own == DelegationBudget(max_wall_seconds=5, max_tokens=10, max_cost=0.1)
    agent = FakeExternalAgent([Finish()])
    run_delegation(agent, request_for(workspace), mandate)
    assert agent.session.request.budget.max_wall_seconds == 60.0


# --------------------------------------------------------------------------- the parent's budget


@pytest.mark.parametrize(
    ("own", "mandate_limits", "remaining", "expected"),
    [
        (
            DelegationBudget(max_wall_seconds=600, max_tokens=10_000, max_cost=2.0, max_actions=50),
            Budgets(max_wall_seconds=1800, max_tokens=20_000, max_cost=5.0),
            RemainingBudget(tokens=4_000, cost=0.5, wall_seconds=120.0, actions=7),
            DelegationBudget(max_wall_seconds=120.0, max_tokens=4_000, max_cost=0.5, max_actions=7),
        ),
        (
            DelegationBudget(),
            Budgets(max_wall_seconds=None),
            RemainingBudget(tokens=900, actions=3),
            DelegationBudget(max_tokens=900, max_actions=3),
        ),
        (
            DelegationBudget(max_wall_seconds=30, max_tokens=100, max_cost=0.1, max_actions=2),
            Budgets(max_wall_seconds=60),
            RemainingBudget(tokens=5_000, cost=9.0, wall_seconds=999.0, actions=40),
            DelegationBudget(max_wall_seconds=30, max_tokens=100, max_cost=0.1, max_actions=2),
        ),
        (
            DelegationBudget(max_turns=4),
            Budgets(max_wall_seconds=60, max_tokens=50, max_cost=0.0),
            None,
            DelegationBudget(
                max_turns=4, max_wall_seconds=60.0, max_tokens=50, max_cost=0.0, max_actions=60
            ),
        ),
    ],
)
def test_the_budget_never_exceeds_the_mandate_or_what_the_parent_has_left(
    own, mandate_limits, remaining, expected
):
    budget = effective_budget(own, make_mandate(budgets=mandate_limits), remaining)
    assert budget == expected
    for name, field_name in (
        ("tokens", "max_tokens"),
        ("cost", "max_cost"),
        ("wall_seconds", "max_wall_seconds"),
        ("actions", "max_actions"),
    ):
        left = None if remaining is None else getattr(remaining, name)
        if left is not None:
            assert getattr(budget, field_name) <= left, name


def test_an_unknown_or_used_up_remainder_refuses_the_delegation(workspace):
    mandate = make_mandate()
    with pytest.raises(DelegationError, match="remaining cost, tokens budget is unknown"):
        effective_budget(
            DelegationBudget(), mandate, RemainingBudget(unknown=frozenset({"tokens", "cost"}))
        )
    with pytest.raises(DelegationError, match="no tokens, actions budget left"):
        effective_budget(DelegationBudget(), mandate, RemainingBudget(tokens=0, actions=0))
    agent = FakeExternalAgent([Finish()])
    with pytest.raises(DelegationError, match="unknown"):
        start_delegation(
            agent,
            request_for(workspace),
            mandate,
            remaining=RemainingBudget(unknown=frozenset({"actions"})),
        )
    assert agent.sessions == []  # nothing started


def test_the_agent_sees_the_budget_capped_by_what_the_parent_has_left(workspace):
    agent = FakeExternalAgent([Finish()])
    remaining = RemainingBudget(tokens=700, cost=0.25, wall_seconds=45.0, actions=5)
    run_delegation(agent, request_for(workspace), make_mandate(), remaining=remaining)
    seen = agent.session.request.budget
    assert (seen.max_tokens, seen.max_cost, seen.max_wall_seconds, seen.max_actions) == (
        700,
        0.25,
        45.0,
        5,
    )


def test_the_result_reports_what_was_consumed_for_the_parent_to_subtract(workspace):
    usage = DelegateUsage(tokens=300, tokens_basis=REPORTED, cost=0.04, cost_basis=ESTIMATED)
    agent = FakeExternalAgent(
        [Act(read("src/app.py")), Act(write("src/x.py", "w2")), Usage(usage), Finish()]
    )
    remaining = RemainingBudget(tokens=1_000, cost=1.0, wall_seconds=600.0, actions=10)
    outcome = run_delegation(agent, request_for(workspace), make_mandate(), remaining=remaining)
    consumed = outcome.result.consumed
    assert consumed.usage == usage and consumed.actions == 2
    assert consumed.wall_seconds is not None and 0 <= consumed.wall_seconds < 30
    assert consumed.unknown == frozenset()
    after = remaining_after(remaining, consumed)
    assert (after.tokens, after.cost, after.actions) == (700, pytest.approx(0.96), 8)
    assert after.wall_seconds == pytest.approx(600.0 - consumed.wall_seconds)
    assert after.unknown == frozenset()
    json.dumps(outcome.result.to_dict())


def test_an_unknown_consumption_makes_the_parents_remainder_unknown(workspace):
    capabilities = AgentCapabilities(approvals=APPROVALS_NONE, action_events=False)
    agent = FakeExternalAgent([Act(write("src/x.py")), Finish()], capabilities=capabilities)
    remaining = RemainingBudget(tokens=1_000, cost=None, wall_seconds=600.0, actions=10)
    outcome = run_delegation(agent, request_for(workspace), make_mandate(), remaining=remaining)
    consumed = outcome.result.consumed
    assert consumed.usage == UNKNOWN_USAGE  # unknown stays unknown, never zero
    assert consumed.actions is None  # the agent does not observe each action
    assert consumed.unknown == frozenset({"tokens", "cost", "actions"})
    after = remaining_after(remaining, consumed)
    assert after.unknown == frozenset({"tokens", "actions"})  # limited, consumption unknown
    assert (after.tokens, after.actions, after.cost) == (None, None, None)  # cost: no limit
    # Wall time is rounded to the millisecond, so a fast run may consume 0.0 of it.
    assert consumed.wall_seconds is not None
    assert after.wall_seconds == pytest.approx(600.0 - consumed.wall_seconds)
    with pytest.raises(DelegationError, match="unknown"):
        effective_budget(DelegationBudget(), make_mandate(), after)
    # An unknown remainder stays unknown; an overspent figure is left at zero.
    again = remaining_after(
        after,
        Consumption(DelegateUsage(tokens=5, tokens_basis=REPORTED), wall_seconds=9999.0, actions=1),
    )
    assert again.unknown == frozenset({"tokens", "actions"}) and again.wall_seconds == 0


def test_the_action_budget_refuses_further_actions_where_the_agent_asks_first(workspace):
    agent = FakeExternalAgent(
        [
            Act(read("src/app.py", "r1")),
            Act(write("src/a.py", "w1")),
            Act(write("src/b.py", "w2")),
            Finish(),
        ]
    )
    request = request_for(workspace, budget=DelegationBudget(max_actions=2))
    outcome = run_delegation(agent, request, make_mandate())
    (refusal,) = outcome.result.refused
    assert refusal.reason_code == REASON_ACTION_BUDGET and refusal.action_id == "w2"
    assert outcome.delta.created == ("src/a.py",)
    assert outcome.result.consumed.actions == 2 and outcome.result.status == COMPLETED


def test_an_action_asked_about_twice_counts_once(workspace):
    # Asked about twice before it runs (a hook and a permission callback, say): one action.
    agent = FakeExternalAgent(
        [Act(write("src/a.py", "w1"), emit_event=False), Act(write("src/a.py", "w1")), Finish()]
    )
    request = request_for(workspace, budget=DelegationBudget(max_actions=1))
    outcome = run_delegation(agent, request, make_mandate())
    assert outcome.result.refused == ()


def test_the_action_budget_interrupts_an_agent_that_does_not_ask(workspace):
    capabilities = AgentCapabilities(approvals=APPROVALS_NONE, action_events=True, interrupt=True)
    agent = FakeExternalAgent(
        [Act(write("src/a.py")), Act(write("src/b.py")), Block(), Finish()],
        capabilities=capabilities,
    )
    request = request_for(workspace, budget=DelegationBudget(max_actions=1))
    outcome = run_delegation(agent, request, make_mandate())
    (stop,) = events_of(outcome, BudgetEvent)
    assert (stop.limit, stop.value, stop.maximum) == ("actions", 2, 1)
    assert outcome.result.status == INTERRUPTED and outcome.result.error.code == ERROR_BUDGET
    assert outcome.result.consumed.actions == 2  # what really happened, for the parent


@pytest.mark.parametrize(
    "build",
    [
        lambda: RemainingBudget(tokens=-1),
        lambda: RemainingBudget(cost=float("nan")),
        lambda: RemainingBudget(actions=1.5),
        lambda: RemainingBudget(unknown={"tokens"}),
        lambda: RemainingBudget(unknown=frozenset({"turns"})),
        lambda: RemainingBudget(tokens=5, unknown=frozenset({"tokens"})),
        lambda: Consumption(usage={"tokens": 1}),
        lambda: Consumption(wall_seconds=-1.0),
        lambda: Consumption(actions=-2),
        lambda: DelegationBudget(max_actions=0),
    ],
)
def test_budget_values_are_validated(build):
    with pytest.raises((ValueError, TypeError)):
        build()


# --------------------------------------------------------------------------- guidance


def test_guidance_reaches_an_agent_that_takes_it(workspace):
    agent = FakeExternalAgent([Block(), Finish("guided")])
    run = start_delegation(agent, request_for(workspace), make_mandate())
    run.send_guidance("Prefer a pure function.")
    outcome = run.wait()
    assert agent.session.guidance == ["Prefer a pure function."]
    (event,) = events_of(outcome, GuidanceEvent)
    assert event.delivered and event.text == "Prefer a pure function."
    assert outcome.result.status == COMPLETED
    with pytest.raises(GuidanceRefused, match="ended"):
        run.send_guidance("too late")
    assert run.wait() is outcome  # the outcome is computed once


def test_guidance_is_refused_never_dropped_when_the_agent_cannot_take_it(workspace):
    capabilities = AgentCapabilities(approvals=APPROVALS_PER_ACTION, interrupt=True)
    agent = FakeExternalAgent([Block(seconds=0.2), Finish()], capabilities=capabilities)
    run = start_delegation(agent, request_for(workspace), make_mandate())
    with pytest.raises(GuidanceRefused, match="cannot take guidance"):
        run.send_guidance("Stop using globals.")
    outcome = run.wait()
    assert agent.session.guidance == []
    (event,) = events_of(outcome, GuidanceEvent)
    assert not event.delivered and "cannot take guidance" in event.reason
    with pytest.raises(ValueError):
        run.send_guidance(" ")
    with pytest.raises(ValueError):
        run.send_guidance("x" * 5000)


def test_guidance_the_adapter_rejects_is_recorded_as_refused(workspace):
    agent = FakeExternalAgent([Block(), Finish()])
    run = start_delegation(agent, request_for(workspace), make_mandate())

    def broken(text):
        raise RuntimeError("pipe closed")

    def silent_refusal(text):
        raise GuidanceRefused("")

    agent.session.send_guidance = broken
    with pytest.raises(GuidanceRefused, match="RuntimeError"):
        run.send_guidance("hello")
    agent.session.send_guidance = silent_refusal
    with pytest.raises(GuidanceRefused, match="refused"):
        run.send_guidance("hello again")
    run.interrupt()
    outcome = run.wait()
    assert [e.delivered for e in events_of(outcome, GuidanceEvent)] == [False, False]
    assert outcome.result.status == INTERRUPTED and outcome.result.error is None


def test_interrupt_and_close_follow_the_agent_capabilities(workspace):
    capabilities = AgentCapabilities(approvals=APPROVALS_NONE)
    agent = FakeExternalAgent([Block(), Finish()], capabilities=capabilities)
    run = start_delegation(agent, request_for(workspace), make_mandate())
    with pytest.raises(DelegationUnsupported):
        run.interrupt()
    run.close()
    assert run.wait().result.status == INTERRUPTED


# --------------------------------------------------------------------------- usage, resume


def test_unknown_usage_stays_unknown(workspace):
    result = run_delegation(FakeExternalAgent([Finish()]), request_for(workspace), make_mandate())
    assert result.result.usage == UNKNOWN_USAGE
    assert (result.result.usage.tokens, result.result.usage.tokens_basis) == (None, UNKNOWN)
    assert (result.result.usage.cost, result.result.usage.cost_basis) == (None, UNKNOWN)


def test_reported_and_estimated_usage_keep_their_marks(workspace):
    usage = DelegateUsage(tokens=1234, tokens_basis=REPORTED, cost=0.02, cost_basis=ESTIMATED)
    outcome = run_delegation(
        FakeExternalAgent([Usage(usage), Finish()]), request_for(workspace), make_mandate()
    )
    assert outcome.result.usage == usage


def test_usage_reported_only_in_events_is_kept_when_the_result_has_none(workspace):
    usage = DelegateUsage(tokens=10, tokens_basis=REPORTED)
    agent = FakeExternalAgent([Usage(usage), Finish()])
    run = start_delegation(agent, request_for(workspace), make_mandate())
    agent.session.done.wait(5)
    agent.session.result = DelegationResult(COMPLETED, session="s")  # the result forgot it
    # Kept, as what it is: the session's total was never reported, so only a lower bound.
    assert run.wait().result.usage == DelegateUsage(10, "lower_bound")


def test_resume_passes_the_session_reference(workspace):
    agent = FakeExternalAgent([Finish()])
    outcome = run_delegation(agent, request_for(workspace, resume="sess-42"), make_mandate())
    assert agent.session.request.resume == "sess-42"
    assert outcome.result.session == "sess-42"
    started = outcome.events[0].event
    assert started.session == "sess-42"
    stateless = FakeExternalAgent([Finish()], capabilities=AgentCapabilities())
    with pytest.raises(DelegationUnsupported, match="resume"):
        start_delegation(stateless, request_for(workspace, resume="sess-42"), make_mandate())


# --------------------------------------------------------------------------- environment


def test_nothing_from_the_environment_reaches_the_adapter_but_the_allowlist(workspace, monkeypatch):
    secrets = {
        "ANTHROPIC_API_KEY": "sk-ant-secret-value-0000000000",
        "CLAUDE_CODE_OAUTH_TOKEN": "oauth-secret",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "DATABASE_URL": "postgres://user:pw@db/x",
        "HOME": "/home/owner",
        "SSH_AUTH_SOCK": "/tmp/agent.sock",
    }
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    agent = FakeExternalAgent([Finish()])
    run_delegation(agent, request_for(workspace), make_mandate())
    environment = agent.session.environment
    assert set(environment) <= set(DEFAULT_ENV_ALLOWLIST)
    assert environment["PATH"] == "/usr/bin:/bin"
    assert not set(secrets.values()) & set(environment.values())

    explicit = FakeExternalAgent([Finish()])
    run_delegation(
        explicit,
        request_for(workspace),
        make_mandate(),
        env_allowlist=("LANG",),
        environ={"LANG": "C.UTF-8", "PATH": "/x"},
    )
    assert explicit.session.environment == {"LANG": "C.UTF-8"}


@pytest.mark.parametrize("name", ["ANTHROPIC_API_KEY", "GITHUB_TOKEN", "MY_SECRET", "bad name"])
def test_a_credential_like_or_invalid_name_is_refused_in_the_allowlist(name):
    with pytest.raises(DelegationError):
        delegation_environment((name,), {})


# --------------------------------------------------------------------------- the request


def test_the_request_the_agent_sees_carries_the_authority_from_the_mandate(workspace):
    mandate = make_mandate(destinations=("pypi.org",))
    agent = FakeExternalAgent([Finish()])
    request = request_for(
        workspace,
        deliverables=("src/greet.py", "tests/test_greet.py"),
        context=(ContextReference("src/app.py", "the entry point"),),
        variant="sonnet",
        authority="anything goes",  # never trusted: rendered from the mandate instead
    )
    run_delegation(agent, request, mandate)
    seen = agent.session.request
    assert seen.authority == authority_summary(mandate)
    assert "anything goes" not in seen.authority
    assert "pypi.org" in seen.authority and "**/.env*" in seen.authority
    assert seen.mandate_digest == mandate.digest()
    assert seen.workspace == workspace and seen.variant == "sonnet"
    lines = authority_summary(
        make_mandate(auto_level=None, file_globs=(), allowed_commands=("*",), protected_paths=()),
        [HostCapability("lookup", "Look up.", {"type": "object"})],
    )
    assert "may run commands" in lines and "lookup" in lines and "Every action" in lines
    assert "may not change any file" in lines and "may not reach the network" in lines
    assert "may not run commands" in authority_summary(make_mandate(allowed_commands=()))


def test_start_refuses_what_the_agent_cannot_do(workspace, tmp_path):
    capability = HostCapability("lookup", "Look up.", {"type": "object"})
    plain = AgentCapabilities()
    with pytest.raises(DelegationUnsupported, match="structured"):
        start_delegation(
            FakeExternalAgent([], capabilities=plain),
            request_for(workspace, output_schema={"type": "object"}),
            make_mandate(),
        )
    with pytest.raises(DelegationUnsupported, match="host capabilities"):
        start_delegation(
            FakeExternalAgent([], capabilities=plain),
            request_for(workspace, capabilities=(capability,)),
            make_mandate(),
            handlers={"lookup": lambda arguments: "x"},
        )
    with pytest.raises(DelegationError, match="handler"):
        start_delegation(
            FakeExternalAgent([]),
            request_for(workspace, capabilities=(capability,)),
            make_mandate(),
        )
    with pytest.raises(DelegationError, match="existing directory"):
        start_delegation(FakeExternalAgent([]), request_for(str(tmp_path / "no")), make_mandate())


@pytest.mark.parametrize(
    "build",
    [
        lambda ws: DelegationRequest(" ", ws),
        lambda ws: DelegationRequest("x", "relative/path"),
        lambda ws: DelegationRequest("x", ws, resume=" "),
        lambda ws: DelegationRequest("x", ws, variant=""),
        lambda ws: DelegationRequest("x", ws, budget={"max_turns": 1}),
        lambda ws: DelegationRequest(
            "x",
            ws,
            capabilities=(
                HostCapability("a", "A.", {"type": "object"}),
                HostCapability("a", "A again.", {"type": "object"}),
            ),
        ),
        lambda ws: ContextReference(""),
        lambda ws: HostCapability("Bad-Name", "x", {"type": "object"}),
        lambda ws: HostCapability("a", " ", {"type": "object"}),
        lambda ws: HostCapability("a", "x", {"type": "array"}),
        lambda ws: HostCapability("a", "x", {"type": "object", "oneOf": []}),
        lambda ws: HostCapability("a", "x", {"type": "object"}, level=3),
        lambda ws: DelegationBudget(max_turns=0),
        lambda ws: DelegationBudget(max_turns=1.5),
        lambda ws: DelegationBudget(max_wall_seconds=float("inf")),
        lambda ws: DelegationBudget(max_tokens=True),
        lambda ws: DelegationBudget(max_cost=-1),
        lambda ws: DelegateUsage(tokens=-1, tokens_basis=REPORTED),
        lambda ws: DelegateUsage(tokens=1),
        lambda ws: DelegateUsage(cost=1.0, cost_basis="guessed"),
        lambda ws: AgentCapabilities(approvals="sometimes"),
        lambda ws: DelegationResult("done"),
        lambda ws: DelegationResult(COMPLETED, control="total"),
        lambda ws: DelegationResult(COMPLETED, observation="psychic"),
    ],
)
def test_contract_values_are_validated(workspace, build):
    with pytest.raises((ValueError, TypeError)):
        build(workspace)


def test_a_zero_cost_budget_is_allowed():
    assert DelegationBudget(max_cost=0).max_cost == 0


# --------------------------------------------------------------------------- host capabilities


def test_host_capability_calls_route_back_to_the_host(workspace):
    schema = {
        "type": "object",
        "properties": {"id": {"type": "string"}},
        "required": ["id"],
        "additionalProperties": False,
    }
    capabilities = (
        HostCapability("lookup", "Look up a record.", schema),
        HostCapability("explode", "Fails.", {"type": "object"}),
        HostCapability("raw", "Returns a result object.", {"type": "object"}),
        HostCapability("text", "Returns text.", {"type": "object"}),
    )
    calls: list[dict] = []

    def lookup(arguments):
        calls.append(dict(arguments))
        return {"id": arguments["id"], "name": "Ada"}

    handlers = {
        "lookup": lookup,
        "explode": lambda arguments: 1 / 0,
        "raw": lambda arguments: CapabilityResult("raw", is_error=True),
        "text": lambda arguments: "plain",
    }
    agent = FakeExternalAgent(
        [
            Call("lookup", {"id": "7"}),
            Call("lookup", {"nope": 1}),
            Call("missing", {}),
            Call("explode", {}),
            Call("raw", {}),
            Call("text", {}),
            Finish(),
        ]
    )
    outcome = run_delegation(
        agent, request_for(workspace, capabilities=capabilities), make_mandate(), handlers=handlers
    )
    results = agent.session.capability_results
    assert calls == [{"id": "7"}]
    assert json.loads(results[0].text) == {"id": "7", "name": "Ada"}
    assert results[1].is_error and "ZeroDivisionError" in results[1].text
    assert results[2] == CapabilityResult("raw", is_error=True)
    assert results[3] == CapabilityResult("plain")
    assert [r.reason_code for r in outcome.result.refused] == [
        REASON_INVALID_ARGUMENTS,
        REASON_CAPABILITY_NOT_OFFERED,
    ]
    run = start_delegation(
        FakeExternalAgent([Finish()]),
        request_for(workspace, capabilities=capabilities),
        make_mandate(),
        handlers=handlers,
    )
    assert run._invoke("lookup", {"bad": 1}).is_error  # the host re-checks the schema
    assert run._invoke("ghost", {}).is_error
    run.wait()


# --------------------------------------------------------------------------- the event log


def test_the_event_log_is_bounded_redacted_and_serializable(workspace):
    secret = "sk-ant-api03-" + "A" * 40
    agent = FakeExternalAgent(
        [
            Progress(f"using key {secret} and password=hunter2 " + "x" * 6000),
            Act(command(f"curl -H 'Authorization: Bearer {secret}' pytest")),
            Fail("execution_error", f"token={secret}"),
        ],
        capabilities=AgentCapabilities(approvals=APPROVALS_NONE, action_events=True),
    )
    seen: list = []
    outcome = run_delegation(agent, request_for(workspace), make_mandate(), on_event=seen.append)
    text = json.dumps([record.to_dict() for record in outcome.events])
    assert secret not in text and "hunter2" not in text and REDACTED in text
    progress = events_of(outcome, ProgressEvent)[0]
    assert len(progress.text) <= 4000 and progress.text.endswith("…")
    assert [record.sequence for record in outcome.events] == list(range(1, len(outcome.events) + 1))
    assert seen == list(outcome.events)
    assert outcome.result.status == FAILED
    json.dumps(outcome.result.to_dict())
    assert redact(12345, 3) == "12…"


def test_an_observer_that_raises_does_not_break_the_run(workspace):
    def observer(record):
        raise RuntimeError("observer bug")

    outcome = run_delegation(
        FakeExternalAgent([Progress("x"), Finish()]),
        request_for(workspace),
        make_mandate(),
        on_event=observer,
    )
    assert outcome.result.status == COMPLETED


def test_unknown_event_objects_are_ignored(workspace):
    agent = FakeExternalAgent([Finish()])
    run = start_delegation(agent, request_for(workspace), make_mandate())
    run._emit("not an event")  # type: ignore[arg-type]
    assert all(record.event != "not an event" for record in run.wait().events)


# --------------------------------------------------------------------------- failures


def test_a_start_failure_is_a_failed_delegation_with_its_reason(workspace):
    agent = FakeExternalAgent([], start_error=RuntimeError("no harness here"))
    outcome = run_delegation(agent, request_for(workspace), make_mandate())
    assert outcome.result.status == FAILED and outcome.result.error.code == ERROR_START
    assert "no harness here" in outcome.result.error.message
    (failed,) = events_of(outcome, FailedEvent)
    assert failed.error.code == ERROR_START
    assert outcome.delta.changes == ()
    run = start_delegation(agent, request_for(workspace), make_mandate())
    with pytest.raises(GuidanceRefused, match="ended"):
        run.send_guidance("hello")
    run.interrupt()  # nothing to interrupt
    run.close()


def test_a_session_whose_wait_raises_fails_the_delegation(workspace):
    agent = FakeExternalAgent([Finish()], wait_error=RuntimeError("lost"))
    outcome = run_delegation(agent, request_for(workspace), make_mandate())
    assert outcome.result.status == FAILED and outcome.result.error.code == ERROR_INTERNAL


def test_close_and_interrupt_errors_do_not_break_the_runner(workspace):
    agent = FakeExternalAgent([Block(ignore_stop=True, seconds=0.3)])
    run = start_delegation(
        agent,
        request_for(workspace, budget=DelegationBudget(max_wall_seconds=0.05)),
        make_mandate(),
        interrupt_grace=0.05,
    )

    def boom():
        raise RuntimeError("gone")

    agent.session.interrupt = boom
    agent.session.close = boom
    assert run.wait().result.error.code == ERROR_DID_NOT_STOP


def test_a_completed_session_with_an_action_counts_its_kinds(workspace):
    agent = FakeExternalAgent(
        [Act(command("pytest -q")), Act(write("src/x.py", "w2")), Act(read("src/app.py")), Finish()]
    )
    outcome = run_delegation(agent, request_for(workspace), make_mandate())
    assert outcome.result.actions == {COMMAND: 1, FILE_CHANGE: 1, READ: 1}
    assert outcome.result.agent == "fake"
    assert len(events_of(outcome, ActionEvent)) == 3


def test_actions_describe_themselves_briefly():
    assert command("pytest -q").describe() == "run: pytest -q"
    assert write("a.py").describe() == "change a.py"
    assert read("a.py").describe() == "read a.py"
    assert DelegateAction(WEB, "WebFetch", destinations=("x.org",)).describe() == "reach x.org"
    call = DelegateAction(TOOL_CALL, "mcp__h__lookup", capability="lookup")
    assert call.describe() == "call host capability lookup"
    assert DelegateAction(INTERNAL, "TodoWrite").describe() == "internal: TodoWrite"
    assert DelegateAction(OTHER, "X", summary="token=abc").describe() == "token=[redacted]"


def test_path_inside(tmp_path):
    (tmp_path / "a").mkdir()
    assert path_inside(tmp_path, tmp_path / "a")
    assert path_inside(tmp_path, tmp_path)
    assert not path_inside(tmp_path / "a", tmp_path)


def test_the_runner_never_writes_into_the_workspace(workspace):
    before = snapshot_workspace(workspace)
    run_delegation(
        FakeExternalAgent([Progress("hi"), Finish()]), request_for(workspace), make_mandate()
    )
    assert snapshot_workspace(workspace) == before


def test_concurrent_guidance_and_wait(workspace):
    agent = FakeExternalAgent([Block(), Block(), Finish()])
    run = start_delegation(agent, request_for(workspace), make_mandate())
    outcome: list = []
    waiter = threading.Thread(target=lambda: outcome.append(run.wait()))
    waiter.start()
    run.send_guidance("first")
    time.sleep(0.05)
    run.send_guidance("second")
    waiter.join(5)
    assert outcome and outcome[0].result.status == COMPLETED
    assert agent.session.guidance == ["first", "second"]
