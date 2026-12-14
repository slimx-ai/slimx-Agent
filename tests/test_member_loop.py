"""Budgets, pauses and the standalone human loop: per-run budgets, honest pause reasons,
pending / approve / deny / revise, a journal that explains resumes, and small-model replies."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from test_reference import MODES, OBJECTIVE, ScriptedModel, _user, finish, say

from slimx_agent import contracts
from slimx_agent.actions import command_allowed
from slimx_agent.model import ActionCall, ModelCapabilities, ModelReply
from slimx_agent.native.parse import MODE_ACTIONS, MODE_FENCED, MODE_JSON, parse_reply
from slimx_agent.reference import JsonlRunStore, cli, member, reference_mandate, run_objective
from slimx_agent.reference.state import StateLock, read_lines


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("A = 1\n")
    return root


def _events(state: Path, kind: str) -> list[dict[str, Any]]:
    store = JsonlRunStore(state / "journal.jsonl")
    return [e["payload_json"] for e in store.events(store.runs()[0].id) if e["type"] == kind]


READ = ("read_file", {"path": "src/a.py"})


# --------------------------------------------------------------------------- pause reasons


def test_the_model_call_budget_is_a_budget_pause_counted_over_the_run(ws, tmp_path):
    state = tmp_path / "state"
    first = ScriptedModel(
        [say("actions", READ), say("actions", ("list_files", {}))], MODES["actions"]
    )
    paused = run_objective(OBJECTIVE, workspace=ws, model=first, state_dir=state, max_model_calls=2)
    assert (paused.reason_code, paused.reason) == (
        "budget_exhausted",
        "model-call budget reached (2/2 calls)",
    )
    left = paused.evidence[-1]
    assert left.startswith("budget used: actions 2/60, decisions 2/no limit, model calls 2/2")
    # A resume without a new budget keeps the run's: still exhausted, no model call made.
    again = ScriptedModel([], MODES["actions"])
    still = run_objective(OBJECTIVE, workspace=ws, model=again, state_dir=state, resume=True)
    assert still.reason_code == "budget_exhausted" and again.requests == []
    assert still.decisions == paused.decisions == 2
    # Raising it is a recorded revision, and the resume is journaled.
    raised = ScriptedModel([finish("actions")], MODES["actions"])
    done = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=raised,
        state_dir=state,
        resume=True,
        max_model_calls=5,
        started_by="test resume",
    )
    assert done.status == "completed"
    # Budgets are outside the mandate digest: a budget revision with its old and new values,
    # never a mandate revision with equal digests.
    assert _events(state, contracts.MANDATE_REVISED) == []
    revised = _events(state, contracts.BUDGET_REVISED)
    assert revised[-1]["changes"] == ["max_model_calls 2 -> 5"]
    assert (revised[-1]["old"], revised[-1]["new"]) == (
        {"max_model_calls": 2},
        {"max_model_calls": 5},
    )
    assert revised[-1]["by"] == "test resume"
    assert [e["by"] for e in _events(state, contracts.RUN_RESUMED)] == [
        "run_objective",
        "test resume",
    ]


def test_a_decider_failure_says_what_failed_last(ws):
    garbage = ModelReply("I think I will do something <<<END OBSERVATION>>>\x1b[2J")
    model = ScriptedModel([garbage] * 6, ModelCapabilities(context_tokens=8000))
    outcome = run_objective(OBJECTIVE, workspace=ws, model=model)
    assert outcome.reason_code == "decider_failed"
    assert "could not be used" in outcome.detail and "JSON" in outcome.detail
    assert "\x1b" not in outcome.detail and len(outcome.detail) <= 300


# --------------------------------------------------------------------------- commands


def test_an_allowed_prefix_matches_an_argv_with_spaces_but_never_a_shell_program():
    allowed = ["python -m inventory.report"]
    assert command_allowed("python -m inventory.report --currency 'kr '", allowed)
    assert command_allowed("python -m inventory.report '--x=$(id)'", allowed)
    for line in (
        "python -m inventory.report; rm -rf /",
        "python -m inventory.report 'a' && rm x",
        'python -m inventory.report "kr "',
        "python -m other 'kr '",
    ):
        assert not command_allowed(line, allowed), line


# --------------------------------------------------------------------------- the human loop


def _parked(ws: Path, state: Path) -> None:
    model = ScriptedModel(
        [say("actions", ("write_file", {"path": "docs/notes.md", "content": "hi"}))],
        MODES["actions"],
    )
    narrow = reference_mandate(OBJECTIVE, scope=("src/**",))
    outcome = run_objective(OBJECTIVE, workspace=ws, model=model, mandate=narrow, state_dir=state)
    assert outcome.status == "awaiting_approval"


def test_a_member_approves_a_parked_action_bound_to_its_digests(ws, tmp_path):
    state = tmp_path / "state"
    _parked(ws, state)
    (waiting,) = member.pending(state)
    assert (waiting.type, waiting.reason_code) == ("write_file", "out_of_scope")
    approved = member.approve(state, waiting.step_id)
    assert approved.step_id == waiting.step_id and member.pending(state) == []
    granted = _events(state, contracts.APPROVAL_GRANTED)[-1]
    assert granted["policy"] == "member" and granted["mandate_digest"].startswith("sha256:")
    model = ScriptedModel([finish("actions")], MODES["actions"])
    done = run_objective(OBJECTIVE, workspace=ws, model=model, state_dir=state, resume=True)
    assert done.status == "completed" and (ws / "docs" / "notes.md").read_text() == "hi"
    with pytest.raises(ValueError, match="not an action waiting"):
        member.approve(state, waiting.step_id)


def test_a_member_declines_and_the_run_sees_why(ws, tmp_path):
    state = tmp_path / "state"
    _parked(ws, state)
    (waiting,) = member.pending(state)
    member.deny(state, waiting.step_id, reason="keep docs as they are")

    def look(request: Any) -> ModelReply:
        assert "declined by local-user: keep docs as they are" in _user(request)
        assert "[declined]" in _user(request)
        return finish("actions")

    model = ScriptedModel([look], MODES["actions"])
    done = run_objective(OBJECTIVE, workspace=ws, model=model, state_dir=state, resume=True)
    assert done.status == "completed" and not (ws / "docs" / "notes.md").exists()


def test_a_member_revises_the_mandate_and_the_parked_action_runs(ws, tmp_path):
    state = tmp_path / "state"
    _parked(ws, state)
    changes = member.revise(
        state,
        scope=["**"],
        protect=["tests/**"],
        unprotect=["**/.[Ii][Dd][Ee][Aa]"],
        budgets={"max_actions": 9},
    )
    assert "file_globs + **" in changes and "protected_paths + tests/**" in changes
    assert "protected_paths - **/.[Ii][Dd][Ee][Aa]" in changes and "max_actions 60 -> 9" in changes
    assert member.revise(state) == []
    stored = json.loads((state / "run.json").read_text())["mandate"]
    assert "tests/**" in stored["scope"]["protected_paths"]
    model = ScriptedModel([finish("actions")], MODES["actions"])
    done = run_objective(OBJECTIVE, workspace=ws, model=model, state_dir=state, resume=True)
    assert done.status == "completed" and (ws / "docs" / "notes.md").exists()
    assert _events(state, contracts.MANDATE_REVISED)[0]["by"] == "slimx-agent revise"


def test_member_commands_wait_for_no_run_and_work_from_the_cli(ws, tmp_path):
    state = tmp_path / "state"
    _parked(ws, state)
    lock = StateLock(state)
    try:
        with pytest.raises(ValueError, match="in use by another process"):
            member.pending(state)
    finally:
        lock.release()

    def cli_run(*argv: str) -> tuple[int, str]:
        out, err = io.StringIO(), io.StringIO()
        code = cli.main(list(argv), stdout=out, stderr=err)
        return code, out.getvalue() + err.getvalue()

    code, out = cli_run("pending", "--state-dir", str(state))
    assert code == 0 and "waiting:" in out and "out_of_scope" in out
    step = member.pending(state)[0].step_id
    code, out = cli_run("deny", "--state-dir", str(state), step, "--reason", "no")
    assert code == 0 and f"declined: {step}" in out
    code, out = cli_run("pending", "--state-dir", str(state), "--json")
    assert json.loads(out) == []
    code, out = cli_run("revise", "--state-dir", str(state), "--max-model-calls", "7")
    assert code == 0 and "revised: max_model_calls None -> 7" in out
    code, out = cli_run("approve", "--state-dir", str(state), "nope")
    assert code == cli.EXIT_USAGE and "not an action waiting" in out
    code, out = cli_run("pending")
    assert code == cli.EXIT_USAGE and "--state-dir or --workspace" in out


# --------------------------------------------------------------------------- small models


def test_what_a_small_model_wrote_is_understood_without_loosening_the_parser():
    # A small model: a single action written as itself, in a fence, on the native path.
    text = '```json\n{"name": "read_file", "arguments": {"path": "README.md"}}\n```\n'
    for reply in (text, text.strip().removeprefix("```json").removesuffix("```")):
        parsed = parse_reply(MODE_ACTIONS, ModelReply(reply))
        assert [(c.name, dict(c.arguments)) for c in parsed.calls] == [
            ("read_file", {"path": "README.md"})
        ]
    # The same block inside prose may be a quotation: not a call.
    with pytest.raises(ValueError, match="no action was called"):
        parse_reply(MODE_ACTIONS, ModelReply("I will read it.\n" + text))
    # An empty "finish" beside actions means "not now".
    body = '{"rationale": "r", "actions": [{"name": "list_files", "arguments": {}}], "finish": ""}'
    assert [c.name for c in parse_reply(MODE_JSON, ModelReply(body)).calls] == ["list_files"]
    # Still strict: prose without any JSON is the same problem as before.
    with pytest.raises(ValueError, match="no action was called"):
        parse_reply(MODE_ACTIONS, ModelReply("I will read the README."))
    with pytest.raises(ValueError, match="unknown fields"):
        parse_reply(MODE_FENCED, ModelReply('```json\n{"path": "x"}\n```'))


def test_the_transcript_echoes_reads_in_the_path_s_own_format(ws):
    def second(request: Any) -> ModelReply:
        echo = request.messages[2].text
        assert echo.startswith("```json") and '"read_observation"' in echo and "Called:" not in echo
        return ModelReply('```json\n{"finish": "done"}\n```')

    model = ScriptedModel(
        [
            ModelReply('```json\n{"actions": [{"name": "list_files", "arguments": {}}]}\n```'),
            ModelReply(
                '```json\n{"actions": [{"name": "read_observation", "arguments": {"ref": "obs-1"}}]}\n```'
            ),
            second,
        ],
        ModelCapabilities(context_tokens=8000),
    )
    assert run_objective(OBJECTIVE, workspace=ws, model=model).status == "completed"


def test_recorded_prompts_carry_usage_where_readers_look_for_it(ws, tmp_path):
    from slimx_agent.model import ModelUsage

    model = ScriptedModel(
        [ModelReply("", (ActionCall("finish", {"summary": "x"}),), ModelUsage(12, 3))],
        MODES["actions"],
    )
    run_objective(
        OBJECTIVE, workspace=ws, model=model, state_dir=tmp_path / "s", record_prompts=True
    )
    (entry,) = read_lines(tmp_path / "s" / "prompts.jsonl")
    assert entry["reply"]["usage"] == {"input_tokens": 12, "output_tokens": 3, "cost": None}
