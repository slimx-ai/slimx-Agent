"""Review round 10: every allowed command runs. A command repeated on a workspace the host's
fingerprint shows unchanged is executed again; it counts as no progress for the stall rule, and
the request states the fact (the earlier step, both exit codes, whether the output differs),
never an earlier observation in place of the new one."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import example_runner
from runner_double import ScriptedRunner
from test_reference import MODES, OBJECTIVE, ScriptedModel, _user, finish, say

from slimx_agent.model import ModelReply
from slimx_agent.reference import JsonlRunStore, reference_mandate, run_objective

CAPS = MODES["actions"]
EVIDENCE = "## Where the work stands"


def _steps(state: Path) -> list[Any]:
    store = JsonlRunStore(state / "journal.jsonl")
    return store.get_steps(store.runs()[0].id)


def _all(request: Any) -> str:
    return "\n".join(message.text for message in request.messages)


def _commands(*allowed: str) -> Any:
    return reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=list(allowed))


def _evidence(request: Any) -> str:
    user = _user(request)
    return user.split(EVIDENCE, 1)[1].split("\n## ", 1)[0] if EVIDENCE in user else ""


def test_a_file_outside_the_workspace_changed_between_two_runs_shows_its_new_content(tmp_path):
    # (1) The workspace fingerprint cannot see a file outside it: the command runs again and
    # returns what it reads now; it is a repeat (no progress) whose output differs.
    ws = tmp_path / "ws"
    ws.mkdir()
    status = tmp_path / "status"
    status.write_text("first state\n")
    cat = ("run_command", {"argv": ["cat", str(status)]})

    def change_outside(request: Any) -> ModelReply:
        status.write_text("second state\n")
        return say("actions", cat)

    model = ScriptedModel([say("actions", cat), change_outside, finish("actions")], CAPS)
    state = tmp_path / "state"
    run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=_commands("cat"),
        runner=example_runner.runner(max_wall_seconds=60),
        state_dir=state,
    )
    first, again = _steps(state)
    assert "second state" in _all(model.requests[2])  # the new content, from a real run
    assert again.output_refs["repeat_of"] == str(first.id)
    assert again.output_refs["repeat_output"] == "different"
    assert "output different" in _evidence(model.requests[2])


def test_run_test_run_again_and_compare_finishes_with_both_runs_executed(tmp_path):
    # (2) "Change nothing, run the report, run the tests, run the report again, say whether the
    # two reports differ": both report runs execute and the request says the outputs match.
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "report.py").write_text("print('total 3')\n")
    report = ("run_command", {"argv": ["python", "report.py"]})
    tests = ("run_command", {"argv": ["python", "-m", "unittest", "-q"]})
    seen: list[str] = []

    def compare(request: Any) -> ModelReply:
        seen.append(_evidence(request))
        return finish("actions", "the two reports are identical")

    model = ScriptedModel(
        [say("actions", report), say("actions", tests), say("actions", report), compare], CAPS
    )
    runner = ScriptedRunner(
        {"python report.py": {"output": "total 3\n"}, "python -m unittest -q": {"output": "OK\n"}}
    )
    state = tmp_path / "state"
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=_commands("python"),
        runner=runner,
        state_dir=state,
        max_model_calls=10,
    )
    assert outcome.status == "completed" and len(model.requests) <= 10
    shown = [request.shown for request in runner.requests]
    assert shown.count("python report.py") == 2  # both report runs executed
    assert "it ran again: the same command ran as #1 on the same workspace content" in seen[0]
    assert "(exit 0 then exit 0; output identical)" in seen[0]


def _time_loop(tmp_path: Path, script: list[Any]) -> tuple[Any, ScriptedModel]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True)
    (ws / "a.txt").write_text("alpha\n")
    ticks = iter(range(1_000))
    runner = ScriptedRunner({"date": lambda workspace, request: {"output": f"{next(ticks)}\n"}})
    model = ScriptedModel(script * 12, CAPS)
    state = tmp_path / "state"
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=_commands("date"),
        runner=runner,
        state_dir=state,
    )
    commands = [s for s in _steps(state) if s.type == "run_command" and s.status == "completed"]
    assert len(runner.requests) == len(commands)  # every run counted really executed
    assert len(commands) >= 2  # the repeat ran too
    return outcome, model


def test_a_command_printing_the_time_stops_with_one_reflection_and_every_run_executes(tmp_path):
    # (3) On an unchanged workspace a repeat is no progress whatever it printed.
    date = say("actions", ("run_command", {"argv": ["date"]}))
    outcome, model = _time_loop(tmp_path / "alone", [date])
    assert outcome.reason_code in ("repeated_action", "no_progress") and outcome.actions <= 4
    assert [r.purpose for r in model.requests].count("reflect") == 1
    read = say("actions", ("read_file", {"path": "a.txt"}))
    outcome, model = _time_loop(tmp_path / "with-read", [date, read])
    assert outcome.reason_code in ("repeated_action", "no_progress") and outcome.actions <= 4
    assert [r.purpose for r in model.requests].count("reflect") == 1


def test_legitimate_work_is_not_stopped_early(tmp_path):
    # (4) The same failing test after each real edit, and revert then re-test: every test run
    # follows a change of the workspace, so none is a repeat and the run goes on.
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.py").write_text("A = 0\n")
    test = say("actions", ("run_command", {"argv": ["make", "test"]}))
    script: list[Any] = []
    for n in range(1, 7):
        script += [say("actions", ("write_file", {"path": "a.py", "content": f"A = {n}\n"})), test]
    model = ScriptedModel([test, *script], CAPS)
    runner = ScriptedRunner({"make test": {"exit": 1, "output": "FAILED\n"}})
    state = tmp_path / "state"
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=_commands("make"),
        runner=runner,
        state_dir=state,
        max_model_calls=12,
    )
    assert outcome.reason_code == "budget_exhausted"  # the budget, never the stall rule
    assert len(runner.requests) == 6
    assert all("repeat_of" not in (s.output_refs or {}) for s in _steps(state))
    # Revert, then re-test: the content is back, but the workspace changed since the first run.
    revert = tmp_path / "revert"
    revert.mkdir()
    (revert / "a.py").write_text("A = 0\n")
    edit = say("actions", ("edit_file", {"path": "a.py", "old_text": "0", "new_text": "1"}))
    back = say("actions", ("edit_file", {"path": "a.py", "old_text": "1", "new_text": "0"}))
    model = ScriptedModel([test, edit, test, back, test, finish("actions")], CAPS)
    state = tmp_path / "revert-state"
    outcome = run_objective(
        OBJECTIVE,
        workspace=revert,
        model=model,
        mandate=_commands("make"),
        runner=ScriptedRunner({"make test": {"exit": 1, "output": "FAILED\n"}}),
        state_dir=state,
    )
    assert outcome.status == "completed"
    tests = [s for s in _steps(state) if s.type == "run_command"]
    assert len(tests) == 3 and all("repeat_of" not in (s.output_refs or {}) for s in tests)
