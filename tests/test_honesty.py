"""What the reference host says matches what it enforces: usage budgets, the mandate summary,
command isolation, the checkpoint's contents and the terminal output."""

from __future__ import annotations

import io
import json
import random
from pathlib import Path
from typing import Any

import pytest
import runner_double
from test_reference import MODES, OBJECTIVE, ScriptedModel, _system, finish, say

from slimx_agent import contracts
from slimx_agent.actions import EffectLevel
from slimx_agent.capabilities import workspace as workspace_pack
from slimx_agent.capabilities.command import (
    RUN_COMMAND,
    UNISOLATED_RUN_COMMAND,
)
from slimx_agent.mandate import (
    ASK,
    AUTO,
    REFUSE,
    RULE_ASKED,
    RULE_CONSENT,
    RULE_DERIVED,
    RULE_FREE,
    RULE_HOST_CLAIMS,
    RULE_REFUSED,
    RULE_SCOPED,
    Budgets,
    Mandate,
    ResourceScope,
    action_rule,
    describe_mandate,
    evaluate,
)
from slimx_agent.model import ActionCall, ModelReply, ModelUsage
from slimx_agent.reference import JsonlRunStore, cli, reference_mandate, run_objective
from slimx_agent.tools import StepOutcomeUnknown


@pytest.fixture
def greet(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "greet.py").write_text('def greet(name):\n    return "Hello " + name\n')
    return root


def _with_usage(reply: ModelReply, tokens: int) -> ModelReply:
    return ModelReply(reply.text, reply.action_calls, ModelUsage(tokens // 2, tokens - tokens // 2))


READ = ("read_file", {"path": "greet.py"})


# --------------------------------------------------------------------------- usage budgets


def test_a_token_budget_is_enforced_from_the_metered_usage(greet):
    model = ScriptedModel(
        [_with_usage(say("actions", READ), 10_000) for _ in range(3)], MODES["actions"]
    )
    mandate = reference_mandate(OBJECTIVE, budgets=Budgets(max_tokens=5_000))
    outcome = run_objective(OBJECTIVE, workspace=greet, model=model, mandate=mandate)
    assert (outcome.status, outcome.reason_code) == ("paused", "budget_exhausted")
    # The call that crosses the budget completes (usage is known only after it).
    assert "token budget reached (10000/5000 tokens)" in outcome.reason
    assert outcome.actions == 1


def test_a_model_that_reports_no_usage_cannot_run_under_a_token_budget(greet):
    model = ScriptedModel([say("actions", READ) for _ in range(3)], MODES["actions"])
    mandate = reference_mandate(OBJECTIVE, budgets=Budgets(max_tokens=100_000))
    outcome = run_objective(OBJECTIVE, workspace=greet, model=model, mandate=mandate)
    assert (outcome.status, outcome.reason_code) == ("paused", "budget_exhausted")
    assert "reported no token usage" in outcome.reason and outcome.actions == 0
    costly = ScriptedModel([_with_usage(say("actions", READ), 5)], MODES["actions"])
    priced = reference_mandate(OBJECTIVE, budgets=Budgets(max_cost=1.0))
    stopped = run_objective(OBJECTIVE, workspace=greet, model=costly, mandate=priced)
    assert "reported no cost" in stopped.reason


@pytest.mark.parametrize("budgets", [Budgets(max_tokens=100_000), Budgets(max_cost=1.0)])
def test_resume_holds_unknown_spend_before_another_decision(greet, tmp_path, budgets):
    state = tmp_path / "state"
    first = ScriptedModel([RuntimeError("reply lost")], MODES["actions"])
    lost = run_objective(
        OBJECTIVE,
        workspace=greet,
        model=first,
        state_dir=state,
        mandate=reference_mandate(OBJECTIVE, budgets=budgets),
    )
    assert lost.reason_code == "decider_error" and len(first.requests) == 1
    fresh = ScriptedModel([finish("actions")], MODES["actions"])
    held = run_objective(OBJECTIVE, workspace=greet, model=fresh, state_dir=state, resume=True)
    assert not fresh.requests and held.decisions == lost.decisions == 1
    assert held.reason_code == "budget_exhausted" and "unknown" in held.reason


def test_a_repair_cannot_spend_past_the_cost_limit(greet):
    malformed = ModelReply("broken", usage=ModelUsage(5, 3, 1.0))
    model = ScriptedModel([malformed, finish("json")], MODES["json"])
    outcome = run_objective(
        OBJECTIVE,
        workspace=greet,
        model=model,
        mandate=reference_mandate(OBJECTIVE, budgets=Budgets(max_cost=1.0)),
    )
    assert [r.purpose for r in model.requests] == ["decide"]
    assert outcome.reason_code == "budget_exhausted" and "cost budget reached" in outcome.reason


def test_the_meter_starts_clean_and_an_unmetered_host_reports_nothing(greet, tmp_path):
    from slimx_agent.reference import InMemoryRunStore, ReferenceHost
    from slimx_agent.reference.state import FileObservations, UsageMeter

    (tmp_path / "usage.json").write_text("[]")
    meter = UsageMeter(tmp_path / "usage.json")
    assert (meter.calls, meter.tokens, meter.cost) == (0, None, None)
    store = InMemoryRunStore()
    host = ReferenceHost(
        store,
        reference_mandate(OBJECTIVE),
        FileObservations(tmp_path / "o"),
        workspace=workspace_pack.Workspace(greet),
    )
    assert host.usage(store.create_run()) is None


def test_metered_usage_survives_a_resume(greet, tmp_path):
    from slimx_agent.model import ModelRefused

    state = tmp_path / "state"
    mandate = reference_mandate(OBJECTIVE, budgets=Budgets(max_tokens=25_000))
    first = ScriptedModel(
        [_with_usage(say("actions", READ), 10_000), ModelRefused("pause")], MODES["actions"]
    )
    run_objective(OBJECTIVE, workspace=greet, model=first, mandate=mandate, state_dir=state)
    assert json.loads((state / "usage.json").read_text())["tokens"] == 10_000
    second = ScriptedModel(
        [
            _with_usage(say("actions", ("list_files", {})), 10_000),
            _with_usage(say("actions", ("list_files", {"depth": 1})), 10_000),
        ],
        MODES["actions"],
    )
    outcome = run_objective(OBJECTIVE, workspace=greet, model=second, state_dir=state, resume=True)
    assert outcome.reason_code == "budget_exhausted" and "30000/25000" in outcome.reason
    assert json.loads((state / "usage.json").read_text())["tokens"] == 30_000


# --------------------------------------------------------------------------- commands


class Unknown:
    """A runner whose every command ends with an unknown outcome (no isolation declared)."""

    def __init__(self) -> None:
        self.calls = 0

    def run(self, workspace: Any, request: Any, *, writes_allowed: Any) -> Any:
        self.calls += 1
        raise StepOutcomeUnknown("lost")


def test_a_command_on_an_unisolated_runner_is_never_replayed(greet, tmp_path):
    runner = Unknown()
    mandate = reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=("make",))
    model = ScriptedModel([say("actions", ("run_command", {"argv": ["make"]}))], MODES["actions"])
    outcome = run_objective(
        OBJECTIVE,
        workspace=greet,
        model=model,
        mandate=mandate,
        runner=runner,
        state_dir=tmp_path / "state",
    )
    assert outcome.reason_code == "outcome_unknown" and runner.calls == 1
    events = JsonlRunStore(tmp_path / "state" / "journal.jsonl").events(outcome.run_id)
    assert contracts.ACTION_RETRIED not in [event["type"] for event in events]
    profile = UNISOLATED_RUN_COMMAND.profile({"argv": ["make"]})
    assert profile.idempotency.value == "manual" and profile.level == EffectLevel.L1
    assert RUN_COMMAND.profile({"argv": ["make"]}).idempotency.value == "replay_safe"


def test_any_command_needs_an_isolated_runner(greet, tmp_path):
    mandate = reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=("*",))
    model = ScriptedModel([], MODES["actions"])
    runner = runner_double.ScriptedRunner()
    with pytest.raises(ValueError, match="only in an attested isolated runner"):
        run_objective(OBJECTIVE, workspace=greet, model=model, mandate=mandate, runner=runner)
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(
        [
            "run",
            "--workspace",
            str(greet),
            "--objective",
            OBJECTIVE,
            "--state-dir",
            str(tmp_path / "s"),
            "--runner",
            runner_double.SPEC,
            "--allow-command",
            "*",
        ],
        model_factory=lambda args: model,
        stdout=out,
        stderr=err,
    )
    assert code == cli.EXIT_USAGE and "attested isolated runner" in err.getvalue()


def test_the_model_is_told_commands_run_without_isolation(greet):
    model = ScriptedModel([finish("actions")], MODES["actions"])
    mandate = reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=("make",))
    runner = runner_double.ScriptedRunner()
    run_objective(OBJECTIVE, workspace=greet, model=model, mandate=mandate, runner=runner)
    system = _system(model.requests[0])
    assert "run_command (Run command (no isolation))" in system
    assert "isolated runner" not in system and "isolated computation" not in system


# --------------------------------------------------------------------------- the summary


def _mandates(seed: int, count: int) -> list[tuple[Mandate, frozenset[str]]]:
    """Mandates with the run's own grants: all grantable tools, or narrower than the
    mandate's (a grant counts only when both hold it)."""
    chooser = random.Random(seed)
    found = []
    for _ in range(count):
        grants = frozenset(chooser.sample(["code_read", "code_write", "web_search"], 2))
        run_grants = chooser.choice(
            [
                frozenset(contracts.GRANTABLE_TOOLS),
                grants,
                frozenset(chooser.sample(sorted(grants), 1)),
                frozenset(),
            ]
        )
        mandate = Mandate(
            brief_digest="sha256:b",
            actor="member",
            auto_level=chooser.choice([None, EffectLevel.L0, EffectLevel.L1, EffectLevel.L2]),
            grants=grants,
            scope=ResourceScope(
                file_globs=chooser.choice([(), ("**",), ("src/**",), ("src/lib/**",)]),
                protected_paths=chooser.choice([(), ("src/secret/**",)]),
                allowed_commands=chooser.choice([(), ("make",), ("*",)]),
            ),
            consented=frozenset(chooser.choice([(), ("web_search",)])),
            honor_review_marks=chooser.random() < 0.3,
        )
        found.append((mandate, run_grants))
    return found


# One descriptor per rule shape, with arguments inside and outside every scope above.
CASES: dict[str, tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]] = {
    "list_files": (workspace_pack.LIST_FILES, [{}], []),
    "web_search": (contracts.BUILTIN_ACTIONS.get("web_search"), [{"query": "x"}], []),
    "write_file": (
        workspace_pack.WRITE_FILE,
        [{"path": "src/a.py", "content": "x"}],
        [{"path": "docs/a.md", "content": "x"}, {"path": "src/secret/k", "content": "x"}],
    ),
    "run_command": (
        UNISOLATED_RUN_COMMAND,
        [{"argv": ["make"]}, {"argv": ["make"], "apply": True}],
        [{"argv": ["rm", "-rf", "x"]}],
    ),
    "apply_patch_sandbox": (contracts.BUILTIN_ACTIONS.get("apply_patch_sandbox"), [{}], []),
    "create_note": (contracts.BUILTIN_ACTIONS.get("create_note"), [{}], []),
    # Tree claims: a staged path may be a whole directory.
    "stage_files": (
        contracts.BUILTIN_ACTIONS.get("stage_files"),
        [{"paths": ["src/lib"]}, {"paths": ["src/lib/a.py"]}],
        [{"paths": ["src"]}, {"paths": ["docs"]}, {"paths": ["src/secret"]}],
    ),
}


def _in_scope(arguments: dict[str, Any], mandate: Mandate) -> bool:
    from slimx_agent.actions import tree_in_scope, tree_protected

    if "paths" in arguments:  # the tree rule
        scope = mandate.scope
        return all(
            not tree_protected(path, scope.protected_paths)
            and tree_in_scope(path, scope.file_globs)
            for path in arguments["paths"]
        )
    return mandate.write_verdict([arguments.get("path", "src/a.py")]) is None


def _verdict(
    descriptor: Any, arguments: dict[str, Any], mandate: Mandate, run_grants: frozenset[str]
) -> str:
    claims = None
    if descriptor.host_claims:
        from slimx_agent.actions import ResourceClaims

        claims = ResourceClaims(writes=("src/a.py",))
    return evaluate(
        descriptor,
        arguments,
        mandate,
        run_grants=run_grants,
        resolved_claims=claims,
    ).decision


@pytest.mark.parametrize("seed", range(6))
def test_every_statement_of_the_summary_holds_under_evaluate(seed):
    for mandate, run_grants in _mandates(seed, 60):
        summary = describe_mandate(
            mandate, [case[0] for case in CASES.values()], run_grants=run_grants
        )
        for name, (descriptor, inside, outside) in CASES.items():
            category, sentence = action_rule(descriptor, mandate, run_grants=run_grants)
            assert f"- {name} ({descriptor.label}): {sentence}" in summary
            inside_verdicts = [_verdict(descriptor, a, mandate, run_grants) for a in inside]
            outside_verdicts = [_verdict(descriptor, a, mandate, run_grants) for a in outside]
            if category == RULE_REFUSED:
                assert set(inside_verdicts + outside_verdicts) == {REFUSE}, (name, mandate)
            elif category in (RULE_ASKED, RULE_CONSENT):
                assert set(inside_verdicts) == {ASK}, (name, mandate)
            elif category == RULE_FREE:
                assert set(inside_verdicts) == {AUTO}, (name, mandate)
            elif category in (RULE_SCOPED, RULE_HOST_CLAIMS):
                # "runs without asking when in scope; otherwise asked", for every path tried.
                for args, verdict in zip(
                    inside + outside, inside_verdicts + outside_verdicts, strict=True
                ):
                    expected = AUTO if _in_scope(args, mandate) else ASK
                    assert verdict == expected, (name, args, mandate)
            else:
                assert category == RULE_DERIVED and mandate.auto_level is not None
                allowed = bool({"make", "*"} & set(mandate.scope.allowed_commands))
                for args, verdict in zip(inside, inside_verdicts, strict=True):
                    level = 2 if args.get("apply") else 1
                    expected = AUTO if allowed and level <= mandate.auto_level else ASK
                    assert verdict == expected, (name, args, mandate)
                if "*" not in mandate.scope.allowed_commands:
                    assert set(outside_verdicts) == {ASK}


def test_usage_budgets_are_listed_only_when_the_host_can_enforce_them():
    mandate = reference_mandate(OBJECTIVE, budgets=Budgets(max_tokens=10, max_cost=2))
    assert "10 tokens" not in describe_mandate(mandate)
    assert "cost" not in describe_mandate(mandate).split("Budgets:")[1]
    enforced = describe_mandate(mandate, enforced_budgets=("tokens", "cost"))
    assert "10 tokens" in enforced and "a cost of 2" in enforced
    assert "isolated" not in describe_mandate(
        reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=("*",))
    )


# --------------------------------------------------------------------------- what is kept


def test_written_content_never_reaches_the_checkpoint_titles_or_log(greet, tmp_path):
    secret = "TOPSECRET-4711"
    state = tmp_path / "state"

    def look(request: Any) -> ModelReply:
        assert secret not in request.messages[1].text
        return finish("actions")

    model = ScriptedModel(
        [
            say("actions", ("write_file", {"path": "token.txt", "content": secret})),
            say(
                "actions", ("edit_file", {"path": "token.txt", "old_text": secret, "new_text": "x"})
            ),
            look,
        ],
        MODES["actions"],
    )
    run_objective(OBJECTIVE, workspace=greet, model=model, state_dir=state)
    (checkpoint,) = state.glob("checkpoint-*.json")
    assert secret not in checkpoint.read_text()
    steps = JsonlRunStore(state / "journal.jsonl").get_steps(
        JsonlRunStore(state / "journal.jsonl").runs()[0].id
    )
    assert all(secret not in step.title for step in steps)
    assert "omitted_text" in steps[0].title


def test_the_cli_prints_no_control_characters(greet, tmp_path):
    model = ScriptedModel(
        [
            say(
                "actions", ("record_note", {"kind": "finding", "text": "bell\x07 and \x1b]0;t\x07"})
            ),
            ModelReply("", (ActionCall("finish", {"summary": "\x1b[2Jdone\x9b"}),)),
        ],
        MODES["actions"],
    )
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(
        [
            "run",
            "--workspace",
            str(greet),
            "--objective",
            OBJECTIVE,
            "--state-dir",
            str(tmp_path / "s"),
        ],
        model_factory=lambda args: model,
        stdout=out,
        stderr=err,
    )
    assert code == cli.EXIT_COMPLETED, err.getvalue()
    text = out.getvalue()
    assert "not checked against the records above): [2Jdone" in text and "bell and ]0;t" in text
    assert not any(ch in text for ch in "\x07\x1b\x9b")
    assert cli.printable("a\tb\nc\x00") == "a\tb\nc"
