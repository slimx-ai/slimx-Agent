"""Review round 11: a finish after a check that did not pass runs the check again; a repeat whose
output was only partly captured is not called identical; a command that only moves a
modification time on every run still stalls; every place that describes finishing says the
summary is the result the people who set the objective read; and an observation no request
carried before a drive stopped is shown with the first request after the resume."""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any

import example_runner
import pytest
from runner_double import ScriptedRunner
from test_reference import MODES, OBJECTIVE, ScriptedModel, _system, _user, finish, say
from test_round5 import _context

from slimx_agent.actions import ActionCatalog
from slimx_agent.capabilities import command
from slimx_agent.capabilities.command import CommandRequest, CommandResult
from slimx_agent.capabilities.workspace import Workspace
from slimx_agent.contracts import GRANTABLE_TOOLS
from slimx_agent.model import ModelRefused, ModelReply
from slimx_agent.native import MemoryCheckpoints
from slimx_agent.native import decider as native
from slimx_agent.native.render import RESULT_SHORT, RESULT_TEXT
from slimx_agent.reference import JsonlRunStore, reference_mandate, run_objective

CAPS = MODES["actions"]


def _steps(state: Path) -> list[Any]:
    store = JsonlRunStore(state / "journal.jsonl")
    return store.get_steps(store.runs()[0].id)


def _commands(*allowed: str, **options: Any) -> Any:
    return reference_mandate(
        OBJECTIVE, run_commands=True, allowed_commands=list(allowed), **options
    )


def test_a_finish_after_a_failed_check_runs_the_check_again(tmp_path):
    # F1: the check reads something outside the workspace; it fails, the outside file is then
    # fixed, and the next finish runs the check again (the workspace digest is unchanged).
    ws = tmp_path / "ws"
    ws.mkdir()
    status = tmp_path / "status"
    status.write_text("failing\n")
    check = ["grep", "-q", "ok", str(status)]

    def grep(workspace: Any, request: Any) -> dict[str, Any]:
        return {"exit": 0 if "ok" in status.read_text() else 1}

    def finish_fixing_after_a_rejection(request: Any) -> ModelReply:
        if "the finish check failed" in _user(request):
            status.write_text("ok\n")  # fixed outside the workspace, after the rejection
        return finish("actions")

    model = ScriptedModel([finish_fixing_after_a_rejection] * 6, CAPS)
    state = tmp_path / "state"
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=_commands(check=check),
        runner=ScriptedRunner({shlex.join(check): grep}),
        check=check,
        state_dir=state,
    )
    assert outcome.status == "completed" and outcome.verified
    checks = [s for s in _steps(state) if s.type == "finish_check"]
    assert [s.output_refs["exit_code"] for s in checks] == [1, 0]


def test_a_repeat_whose_output_was_cut_is_not_called_identical(tmp_path):
    # F2: the runner keeps 512 bytes of head and tail; a same-size change in the middle of the
    # output is not seen in what was captured, so the comparison says it is not known.
    ws = tmp_path / "ws"
    ws.mkdir()
    middle = tmp_path / "middle"
    middle.write_text("AAAA")
    line = f"printf '%0800d' 0; cat {shlex.quote(str(middle))}; printf '%0800d' 0"
    run = ("run_command", {"argv": ["sh", "-c", line]})
    seen: list[str] = []

    def change_middle(request: Any) -> ModelReply:
        middle.write_text("BBBB")
        return say("actions", run)

    def look(request: Any) -> ModelReply:
        seen.append(_user(request))
        return finish("actions")

    model = ScriptedModel([say("actions", run), change_middle, look], CAPS)
    state = tmp_path / "state"
    run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=_commands("sh"),
        runner=example_runner.runner(max_wall_seconds=60, output_bytes=1024),
        state_dir=state,
    )
    first, again = _steps(state)
    assert again.output_refs["repeat_of"] == str(first.id)
    assert again.output_refs["repeat_output"] == "unknown"
    assert "output not compared in full: only part of it was captured" in seen[0]


def test_identical_and_different_speak_for_the_captured_output():
    whole = CommandResult(0, False, "abc", 3)
    cut = CommandResult(0, False, "a…c", 30)  # the runner saw 30 bytes and kept fewer
    assert not command._output_cut(whole) and command._output_cut(cut)
    long = CommandResult(0, False, "x" * (command.MAX_OUTPUT_CHARS + 1), 0)
    assert command._output_cut(long)  # the pack's own clip
    repeats = command.CommandRepeats(lambda: "fp")
    request = CommandRequest(argv=("x",), shown="x")
    repeats.record(request, whole, "fp", "fp", "s1")
    earlier = repeats.earlier(request, "fp")
    assert earlier is not None
    digest = command._output_digest(whole)
    assert command._compared(earlier, digest, False) == "identical"
    assert command._compared(earlier, digest, True) == "unknown"
    assert command._compared(earlier, command._output_digest(cut), True) == "different"


def test_a_command_that_only_moves_a_modification_time_still_stalls(tmp_path):
    # R6: the command touches a workspace file through an absolute path (outside its copy).
    # The example runner reports that as a direct change each time, so it is never a repeat and
    # the file leaves the working set; its outcome is the same each time, and the host's
    # fingerprint is not part of an outcome, so the stall rule stops it.
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("alpha\n")
    read = say("actions", ("read_file", {"path": "a.txt"}))
    touch = say("actions", ("run_command", {"argv": ["touch", str((ws / "a.txt").resolve())]}))
    model = ScriptedModel([read, *[touch] * 12], CAPS)
    state = tmp_path / "state"
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=_commands("touch"),
        runner=example_runner.runner(max_wall_seconds=60),
        state_dir=state,
        max_model_calls=13,
    )
    assert outcome.reason_code in ("repeated_action", "no_progress")
    touches = [s for s in _steps(state) if s.type == "run_command" and s.status == "completed"]
    assert len(touches) <= 4 and [r.purpose for r in model.requests].count("reflect") == 1
    assert all(s.output_refs["direct"] == ["a.txt"] for s in touches)
    assert all("repeat_of" not in (s.output_refs or {}) for s in touches)
    files = "## Files you have read"
    assert "alpha" in _user(model.requests[1]).split(files, 1)[-1]  # read: in the working set
    assert files not in _user(model.requests[2])  # touched directly: it left the working set


def _direct(tmp_path: Path, argv: Any) -> CommandResult:
    """What the example runner reports for one command (``argv(workspace)``) without
    ``apply``, on a fresh workspace holding ``a.txt``."""
    ws = tmp_path / "ws"
    ws.mkdir(parents=True)
    (ws / "a.txt").write_text("alpha\n")
    words = tuple(str(word) for word in argv(ws.resolve()))
    request = CommandRequest(argv=words, shown=shlex.join(words))
    runner = example_runner.runner(max_wall_seconds=60)
    return runner.run(Workspace(ws), request, writes_allowed=lambda paths: None)


def test_a_direct_change_of_metadata_alone_is_a_reported_direct_change(tmp_path):
    touched = _direct(tmp_path / "touch", lambda ws: ["touch", "-d", "2001-01-01", ws / "a.txt"])
    assert touched.direct_changes == ("a.txt",) and touched.changes_listed
    chmodded = _direct(tmp_path / "chmod", lambda ws: ["chmod", "600", ws / "a.txt"])
    assert chmodded.direct_changes == ("a.txt",) and chmodded.changes_listed
    # The same inside the command's copy changes nothing in the workspace, and its copy keeps
    # nothing of a metadata-only change.
    in_copy = _direct(tmp_path / "copy", lambda ws: ["sh", "-c", "touch a.txt; chmod 600 a.txt"])
    assert in_copy.direct_changes == () and in_copy.changed == () and in_copy.changes_listed
    if os.geteuid() != 0:  # an entry the snapshot cannot read: the report is not complete
        closed = _direct(tmp_path / "closed", lambda ws: ["chmod", "000", ws / "a.txt"])
        try:
            assert not closed.changes_listed and closed.direct_changes == ()
        finally:
            (tmp_path / "closed" / "ws" / "a.txt").chmod(0o600)


def test_a_direct_metadata_change_of_a_protected_path_is_a_host_fault(tmp_path):
    ws = tmp_path / "ws"
    (ws / ".vscode").mkdir(parents=True)
    (ws / ".vscode" / "settings.json").write_text("{}\n")
    target = str((ws / ".vscode" / "settings.json").resolve())
    model = ScriptedModel(
        [say("actions", ("run_command", {"argv": ["touch", target]})), finish("actions")], CAPS
    )
    state = tmp_path / "state"
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=_commands("touch"),
        runner=example_runner.runner(max_wall_seconds=60),
        state_dir=state,
    )
    assert outcome.reason_code == "host_error"
    (step,) = _steps(state)
    assert step.status == "failed" and step.error.startswith(command.RUNNER_FAULT)
    assert ".vscode/settings.json" in step.error


def test_every_place_that_describes_finishing_says_what_the_summary_is(tmp_path):
    # Rendering only: whether a model acts on it is for the live runs to show.
    for mode in ("actions", "json", "fenced"):
        ws = tmp_path / mode
        ws.mkdir()
        model = ScriptedModel([finish(mode)], MODES[mode])
        run_objective(OBJECTIVE, workspace=ws, model=model)
        request = model.requests[0]
        system = _system(request)
        assert RESULT_TEXT in system  # the rule
        assert system.count(RESULT_SHORT) >= 1  # the reply format
        cards = [spec.description for spec in request.actions if spec.name == "finish"]
        if mode == "actions":
            assert cards and RESULT_SHORT in cards[0]  # the finish card, as a declared tool
        else:
            assert system.count(RESULT_SHORT) == 2  # the format and the finish card


# --------------------------------------------------------------------------- owed observations

MARKER = "tests ran: 7 passed (marker 4417)"
NEW = "## New observations"


def _a_command(tmp_path: Path) -> tuple[Path, Path, Any, Any]:
    """A workspace, a state directory, a runner whose ``make test`` prints the marker, and the
    reply that runs it."""
    ws = tmp_path / "ws"
    ws.mkdir()
    runner = ScriptedRunner({"make test": {"output": MARKER + "\n"}})
    run = say("actions", ("run_command", {"argv": ["make", "test"]}))
    return ws, tmp_path / "state", runner, run


def _resumed(ws: Path, state: Path, runner: Any, replies: list[Any] | None = None) -> Any:
    """A drive resumed in a fresh process (a new decider restored from the saved state)."""
    resumed = ScriptedModel(replies or [finish("actions")], CAPS)
    run_objective(
        OBJECTIVE,
        workspace=ws,
        model=resumed,
        runner=runner,
        state_dir=state,
        resume=True,
        max_model_calls=10,
    )
    return resumed


def _shown(request: Any) -> bool:
    text = _user(request)
    return NEW in text and MARKER in text.split(NEW, 1)[1]


def test_an_output_the_call_budget_kept_from_the_model_is_shown_after_the_resume(tmp_path):
    ws, state, runner, run = _a_command(tmp_path)
    first = ScriptedModel([run, finish("actions")], CAPS)
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=first,
        mandate=_commands("make"),
        runner=runner,
        state_dir=state,
        max_model_calls=1,  # the call that would show the output is refused before it is made
    )
    assert outcome.reason_code == "budget_exhausted" and len(first.requests) == 1
    assert _shown(_resumed(ws, state, runner).requests[0])


def test_an_output_an_interrupt_kept_from_the_model_is_shown_after_the_resume(tmp_path):
    def interrupted(request: Any) -> ModelReply:
        raise KeyboardInterrupt  # the person stops the process during the model call

    ws, state, runner, run = _a_command(tmp_path)
    first = ScriptedModel([run, interrupted], CAPS)
    with pytest.raises(KeyboardInterrupt):
        run_objective(
            OBJECTIVE,
            workspace=ws,
            model=first,
            mandate=_commands("make"),
            runner=runner,
            state_dir=state,
        )
    assert _shown(_resumed(ws, state, runner).requests[0])


def test_an_output_a_refused_call_kept_from_the_model_comes_from_the_store(tmp_path):
    # A refusal records a (blocked) decision, so the engine does not give the observation
    # again: its text comes from the observation store.
    ws, state, runner, run = _a_command(tmp_path)
    first = ScriptedModel([run, ModelRefused("not now")], CAPS)
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=first,
        mandate=_commands("make"),
        runner=runner,
        state_dir=state,
    )
    assert outcome.reason_code == "decider_blocked"
    resumed = _resumed(ws, state, runner, [say("actions", ("list_files", {})), finish("actions")])
    assert _shown(resumed.requests[0])
    # Once a request carrying it got a reply, it is not shown again.
    assert not _shown(resumed.requests[1])


def test_an_older_checkpoint_restores_with_nothing_owed():
    saved = {"version": native.STATE_VERSION, "mode": "actions", "log": [], "seen": ["a1"]}
    state = native._State.restore(saved, "actions")
    assert state.unshown == [] and state.seen == ["a1"]
    assert state.dump()["unshown"] == []
    # An owed observation that has left the log since is dropped (its log line counted it).
    checkpoints = MemoryCheckpoints()
    checkpoints.save("r", {**saved, "unshown": ["gone"]})
    decider = native.NativeDecider(
        objective=OBJECTIVE,
        model=ScriptedModel([finish("actions")], CAPS),
        catalog=ActionCatalog(GRANTABLE_TOOLS, ()),
        sink=None,  # type: ignore[arg-type]
        checkpoints=checkpoints,
    )
    decider.decide("r", _context([]))
    saved_now = checkpoints.load("r")
    assert saved_now is not None and saved_now["unshown"] == []
