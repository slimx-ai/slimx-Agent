"""Native finishing: spending model calls on progress. The working set follows what a
command's report says, never what its runner attests; an identical command on an unchanged
workspace runs again and counts as no progress; the standing evidence (the files the run
changed, the last result of each command, a passed finish check) is stated near the end of
every request; a stall gets one reflection turn before it pauses; a resumed drive keeps what
the host shows unchanged; an interrupt is recorded on the run."""

from __future__ import annotations

import io
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from runner_double import CHECK_LINE, ScriptedRunner, unittest_check
from test_reference import MODES, OBJECTIVE, ScriptedModel, _user, finish, say

from slimx_agent import contracts
from slimx_agent.actions import ActionCatalog
from slimx_agent.capabilities import command
from slimx_agent.capabilities.command import CommandRepeats, CommandRequest, CommandResult
from slimx_agent.capabilities.workspace import Workspace
from slimx_agent.contracts import GRANTABLE_TOOLS
from slimx_agent.model import ActionCall, ModelRefused, ModelReply
from slimx_agent.native import MemoryCheckpoints, MemoryObservations, NativeDecider
from slimx_agent.native import decider as native
from slimx_agent.objective import LeaseLost, Proposal
from slimx_agent.reference import JsonlRunStore, cli, reference_mandate, run_objective
from slimx_agent.reference.host import workspace_view

CAPS = MODES["actions"]
CHECK = CHECK_LINE.split()
RUN_CHECK = ("run_command", {"argv": CHECK})


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.py").write_text("ALPHA = 1\n")
    (root / "test_a.py").write_text(
        "import unittest\n\n\nclass T(unittest.TestCase):\n    def test(self):\n        pass\n"
    )
    return root


def _events(state: Path, kind: str) -> list[dict[str, Any]]:
    store = JsonlRunStore(state / "journal.jsonl")
    return [e["payload_json"] for e in store.events(store.runs()[0].id) if e["type"] == kind]


def _steps(state: Path) -> list[Any]:
    store = JsonlRunStore(state / "journal.jsonl")
    return store.get_steps(store.runs()[0].id)


def _checked(**options: Any) -> Any:
    return reference_mandate(
        OBJECTIVE, run_commands=True, allowed_commands=["python"], check=CHECK, **options
    )


def _section(request: Any, heading: str) -> str:
    user = _user(request)
    return user.split(heading, 1)[1].split("\n## ", 1)[0] if heading in user else ""


EVIDENCE = "## Where the work stands"
FILES = "## Files you have read"


# --------------------------------------------------------------------------- the working set


def test_a_command_that_kept_nothing_leaves_the_working_set_in_place(ws):
    seen: list[str] = []

    def look(request: Any) -> ModelReply:
        seen.append(_section(request, FILES))
        return finish("actions")

    model = ScriptedModel(
        [say("actions", ("read_file", {"path": "a.py"})), say("actions", RUN_CHECK), look], CAPS
    )
    run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=_checked(),
        runner=ScriptedRunner({CHECK_LINE: unittest_check}),  # attests no isolation
        check=CHECK,
    )
    assert "ALPHA = 1" in seen[0]  # no re-read needed after the check ran on a copy


# --------------------------------------------------------------------------- repeated commands


def test_an_identical_command_on_an_unchanged_workspace_runs_and_is_named_a_repeat(ws, tmp_path):
    runner = ScriptedRunner({CHECK_LINE: unittest_check})
    state = tmp_path / "state"
    model = ScriptedModel(
        [say("actions", RUN_CHECK), say("actions", RUN_CHECK), finish("actions")], CAPS
    )
    run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=_checked(),
        runner=runner,
        check=CHECK,
        state_dir=state,
    )
    first, second, *_ = [s for s in _steps(state) if s.type == "run_command"]
    assert second.output_refs["repeat_of"] == first.id  # it ran, and is named a repeat
    assert second.output_refs["repeat_exit_code"] == first.output_refs["exit_code"] == 0
    assert second.output_refs["repeat_output"] == "identical"
    evidence = _section(model.requests[2], EVIDENCE)
    assert "it ran again: the same command ran as #1 on the same workspace content" in evidence
    assert "(exit 0 then exit 0; output identical)" in evidence
    # Both runs of the agent and the host's finish check ran the command.
    assert [request.shown for request in runner.requests] == [CHECK_LINE] * 3


def test_a_change_in_between_makes_the_command_run_again(ws, tmp_path):
    runner = ScriptedRunner({CHECK_LINE: unittest_check})
    state = tmp_path / "state"
    model = ScriptedModel(
        [
            say("actions", RUN_CHECK),
            say("actions", ("write_file", {"path": "b.py", "content": "BETA = 2\n"})),
            say("actions", RUN_CHECK),
            ModelRefused("pause"),
        ],
        CAPS,
    )
    run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=_checked(),
        runner=runner,
        check=CHECK,
        state_dir=state,
    )
    commands = [s for s in _steps(state) if s.type == "run_command"]
    assert len(runner.requests) == 2 and "repeat_of" not in commands[1].output_refs


def test_only_a_run_that_changed_nothing_can_be_repeated(tmp_path):
    prints = iter(["a", "a", "a", "b", "b", "b"])
    repeats = CommandRepeats(lambda: next(prints))
    plain = CommandRequest(argv=("make",), shown="make")
    fetching = CommandRequest(argv=("curl", "x"), shown="curl x", network="fetch")
    done = CommandResult(0, False, "ok", 2)
    assert repeats.record(plain, done, "a", "a", "s1")
    assert repeats.earlier(plain, repeats.fingerprint()) is not None  # "a": the same workspace
    assert not repeats.record(fetching, done, "a", "a", "s2")
    assert repeats.earlier(fetching, "a") is None  # egress is never a repeat
    assert not repeats.record(plain, done, "a", "b", "s3")  # it changed the workspace
    assert repeats.earlier(plain, "a") is None and repeats.earlier(plain, "b") is None
    assert not repeats.record(plain, CommandResult(None, True, "", 0), "b", "b", "s4")
    assert repeats.earlier(plain, "b") is None  # a timed-out run cannot be repeated
    failing = CommandRepeats(lambda: (_ for _ in ()).throw(OSError("unreadable")))
    assert failing.fingerprint() is None and failing.earlier(plain, None) is None


def test_a_repeated_command_counts_as_no_progress(ws):
    # The same passing command, again and again: each run executes and repeats the first; the
    # decider gets one reflection turn, and repeating it once more pauses without running it.
    model = ScriptedModel([say("actions", RUN_CHECK)] * 6, CAPS)
    runner = ScriptedRunner({CHECK_LINE: unittest_check})
    outcome = run_objective(
        OBJECTIVE, workspace=ws, model=model, mandate=_checked(), runner=runner, check=CHECK
    )
    assert outcome.reason_code == "repeated_action"
    assert len(runner.requests) == outcome.actions == 2  # every run executed


# --------------------------------------------------------------------------- standing evidence


def test_the_evidence_states_a_passed_check_on_the_current_content(ws):
    seen: list[str] = []

    def look(request: Any) -> ModelReply:
        seen.append(_section(request, EVIDENCE))
        return finish("actions")

    def then(reply: Any) -> Any:
        def answer(request: Any) -> ModelReply:
            seen.append(_section(request, EVIDENCE))
            return reply

        return answer

    model = ScriptedModel(
        [
            say("actions", ("write_file", {"path": "a.py", "content": "ALPHA = 2\n"})),
            then(say("actions", RUN_CHECK)),
            then(say("actions", ("write_file", {"path": "b.py", "content": "B = 1\n"}))),
            look,
            finish("actions"),
        ],
        CAPS,
    )
    run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=_checked(),
        runner=ScriptedRunner({CHECK_LINE: unittest_check}),
        check=CHECK,
    )
    after_write, after_check, after_second_write = seen
    assert 'Files this run changed (newest first): "a.py" (#1)' in after_write
    assert "workspace unchanged since" in after_check
    assert 'finish check ("python -m unittest -q") passed on the current content' in after_check
    assert "workspace changed since" in after_second_write and "passed" not in after_second_write


def test_a_resumed_drive_keeps_what_the_host_shows_unchanged(ws, tmp_path):
    state = tmp_path / "state"
    first = ScriptedModel(
        [
            say("actions", ("read_file", {"path": "a.py"})),
            say("actions", RUN_CHECK),
            ModelRefused("pause"),
        ],
        CAPS,
    )
    options = {"mandate": _checked(), "check": CHECK, "state_dir": state}
    runner = ScriptedRunner({CHECK_LINE: unittest_check})
    run_objective(OBJECTIVE, workspace=ws, model=first, runner=runner, **options)
    resumed = ScriptedModel([ModelRefused("pause")], CAPS)
    run_objective(OBJECTIVE, workspace=ws, model=resumed, runner=runner, resume=True, **options)
    request = resumed.requests[0]
    assert "ALPHA = 1" in _section(request, FILES)  # no re-read needed after a resume
    assert "passed on the current content" in _section(request, EVIDENCE)
    # A change between drives: the file goes, and the result is no longer current.
    (ws / "a.py").write_text("ALPHA = 3\n")
    again = ScriptedModel([ModelRefused("pause")], CAPS)
    run_objective(OBJECTIVE, workspace=ws, model=again, runner=runner, resume=True, **options)
    request = again.requests[0]
    assert "ALPHA" not in _section(request, FILES)
    assert "workspace changed since" in _section(request, EVIDENCE)


# --------------------------------------------------------------------------- reflection


def test_a_stall_gets_one_reflection_turn_and_its_text_says_what_to_do(ws):
    # The model reads the same file forever: one reflection turn, then the pause.
    model = ScriptedModel([say("actions", ("read_file", {"path": "a.py"}))] * 12, CAPS)
    outcome = run_objective(OBJECTIVE, workspace=ws, model=model)
    assert outcome.reason_code == "repeated_action"
    reflecting = [r for r in model.requests if "Reflect before you act" in _user(r)]
    assert len(reflecting) == 1
    assert "finish, if the objective is met" in _user(reflecting[0])
    # Its request says what it is for, so a host can tell it apart.
    assert [r.purpose for r in model.requests].count("reflect") == 1
    assert reflecting[0].purpose == "reflect"


def test_the_reflection_is_bounded_across_resumes(ws, tmp_path):
    # A drive is a new epoch for reads (the file may have changed between drives), so the
    # first read of a resumed drive is new information; the repeats after it are a new stall,
    # with its own one reflection. Each drive ends by the stall rule within four model calls
    # (two reads run, one repeat skipped, the reflection), never by a budget, and never with
    # more than one reflection; nothing proposed is left to run on the next resume.
    state = tmp_path / "state"
    model = ScriptedModel([say("actions", ("read_file", {"path": "a.py"}))] * 30, CAPS)
    run_objective(OBJECTIVE, workspace=ws, model=model, state_dir=state)
    for _ in range(3):
        used = len(model.requests)
        outcome = run_objective(OBJECTIVE, workspace=ws, model=model, state_dir=state, resume=True)
        assert outcome.reason_code in ("repeated_action", "no_progress")
        later = model.requests[used:]
        assert len(later) <= 4
        assert sum("Reflect before you act" in _user(r) for r in later) <= 1
        assert "pending" not in [step.status for step in _steps(state)]


# --------------------------------------------------------------------------- fewer model turns


def test_reads_asked_beside_actions_are_answered_with_the_next_decision(ws):
    observation_ref: dict[str, str] = {}

    def mixed(request: Any) -> ModelReply:
        return ModelReply(
            "",
            (
                ActionCall("read_observation", {"ref": observation_ref.get("ref", "obs-1")}),
                ActionCall("write_file", {"path": "b.py", "content": "B = 1\n"}),
            ),
        )

    def look(request: Any) -> ModelReply:
        observation_ref["text"] = _user(request)
        return finish("actions")

    model = ScriptedModel([say("actions", ("read_file", {"path": "a.py"})), mixed, look], CAPS)
    outcome = run_objective(OBJECTIVE, workspace=ws, model=model)
    assert outcome.status == "completed" and (ws / "b.py").read_text() == "B = 1\n"
    assert len(model.requests) == 3  # the write went out with the read: no extra turn
    assert "Results of the reads you asked for with your last actions" in observation_ref["text"]


def test_a_reply_may_batch_more_reads_than_actions(ws):
    for n in range(5):
        (ws / f"m{n}.py").write_text(f"M{n} = {n}\n")
    reads = [("read_file", {"path": f"m{n}.py"}) for n in range(5)] + [
        ("read_file", {"path": "a.py"})
    ]
    model = ScriptedModel([say("actions", *reads), finish("actions")], CAPS)
    outcome = run_objective(OBJECTIVE, workspace=ws, model=model)
    assert outcome.status == "completed" and outcome.actions == 6
    assert [r.purpose for r in model.requests] == ["decide", "decide"]  # no repair turn


def test_a_reason_given_to_the_strategy_s_own_actions_is_no_reply_to_repair(ws, tmp_path):
    # Models give every call a reason, the strategy's own actions included.
    state = tmp_path / "state"
    first = say("actions", ("read_file", {"path": "a.py", "reason": "see the code"}))
    again = ModelReply(
        "",
        (
            ActionCall("update_notes", {"notes": "a.py read", "reason": "remember"}),
            ActionCall("read_observation", {"ref": "obs-1", "reason": "the output again"}),
        ),
    )
    done = ModelReply("", (ActionCall("finish", {"summary": "done", "reason": "met"}),))
    model = ScriptedModel([first, again, done], CAPS)
    outcome = run_objective(OBJECTIVE, workspace=ws, model=model, state_dir=state)
    assert outcome.status == "completed" and len(model.requests) == 3
    assert "repair" not in [r.purpose for r in model.requests]
    last = "\n".join(message.text for message in model.requests[2].messages)
    # The reason is kept as the rationale and stripped from the call itself.
    assert 'update_notes({"notes": "a.py read"})' in last and "update_notes: remember" in last


# --------------------------------------------------------------------------- the host's view


def test_a_read_reports_the_digest_the_host_s_view_shows(ws, tmp_path):
    state = tmp_path / "state"
    model = ScriptedModel(
        [say("actions", ("read_file", {"path": "a.py"})), finish("actions")], CAPS
    )
    run_objective(OBJECTIVE, workspace=ws, model=model, state_dir=state)
    (read,) = [s for s in _steps(state) if s.type == "read_file"]
    view = workspace_view(Workspace(ws))
    assert read.output_refs["sha256"] == view.files["a.py"]
    assert view.fingerprint.startswith("sha256:")
    (ws / ".git").mkdir()
    (ws / ".git" / "HEAD").write_text("ref: x\n")
    assert workspace_view(Workspace(ws)).fingerprint != view.fingerprint
    assert ".git/HEAD" not in workspace_view(Workspace(ws)).files


def test_a_command_report_names_its_direct_changes_and_what_it_kept():
    refs = command.command_refs(CommandResult(0, False, "", 0, ("x.py",), (), False, "", ("y.py",)))
    assert refs["workspace_changed"] == "listed"
    assert (refs["changed_count"], refs["direct_count"], refs["direct"]) == (0, 1, ["y.py"])
    unknown = command.command_refs(CommandResult(0, False, "", 0, changes_listed=False))
    assert unknown["workspace_changed"] == "unknown"


# --------------------------------------------------------------------------- interrupts


def test_an_interrupt_during_a_model_call_is_recorded_on_the_run(ws, tmp_path):
    class Interrupt:
        capabilities = CAPS

        def complete(self, request: Any) -> Any:
            raise KeyboardInterrupt

    state = tmp_path / "state"
    out, err = io.StringIO(), io.StringIO()
    argv = ["run", "--workspace", str(ws), "--objective", OBJECTIVE, "--state-dir", str(state)]
    assert cli.main(argv, model_factory=lambda args: Interrupt(), stdout=out, stderr=err) == 3
    (paused,) = _events(state, contracts.RUN_PAUSED)
    assert paused["reason_code"] == "interrupted" and "running_action_ids" not in paused
    assert JsonlRunStore(state / "journal.jsonl").runs()[0].status == "paused"


def test_an_interrupted_command_is_recorded_on_the_run_too(ws, tmp_path):
    from slimx_agent.tools import StepExecutionError

    class Interrupting(ScriptedRunner):
        def run(self, workspace: Any, request: Any, *, writes_allowed: Any) -> Any:
            self.interrupted = True
            raise StepExecutionError("interrupted (SIGINT): the command was ended")

    state = tmp_path / "state"
    model = ScriptedModel([say("actions", ("run_command", {"argv": ["python", "x"]}))], CAPS)
    with pytest.raises(LeaseLost):
        run_objective(
            OBJECTIVE,
            workspace=ws,
            model=model,
            mandate=reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=["python"]),
            runner=Interrupting(),
            state_dir=state,
        )
    (paused,) = _events(state, contracts.RUN_PAUSED)
    assert paused["reason_code"] == "interrupted"
    (step,) = _steps(state)
    assert step.status == "failed"


# --------------------------------------------------------------------------- the parts, alone


def test_the_host_s_view_covers_links_unreadable_files_and_metadata(ws):
    (ws / "link.py").symlink_to(ws / "a.py")
    secret = ws / "locked.py"
    secret.write_text("X = 1\n")
    secret.chmod(0)
    try:
        view = workspace_view(Workspace(ws))
    finally:
        secret.chmod(0o600)
    assert "link.py" not in view.files and "a.py" in view.files
    if os.geteuid() != 0:
        assert "locked.py" not in view.files  # unreadable: in the fingerprint, not the files


def test_a_finish_check_that_changes_the_workspace_directly_is_a_host_fault(ws, tmp_path):
    runner = ScriptedRunner({CHECK_LINE: {"exit": 0, "direct": ["a.py"]}})
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel([finish("actions"), finish("actions")], CAPS),
        mandate=_checked(),
        runner=runner,
        check=CHECK,
    )
    assert outcome.reason_code == "host_error"


# --------------------------------------------------------------------------- inline runners


class _Where(ScriptedRunner):
    """A runner double that records the thread each command ran on."""

    def __init__(self, results: Any = None) -> None:
        super().__init__(results)
        self.threads: list[int] = []

    def run(self, workspace: Any, request: Any, *, writes_allowed: Any) -> CommandResult:
        self.threads.append(threading.get_ident())
        return super().run(workspace, request, writes_allowed=writes_allowed)


def _handle(ws: Path, runner: Any, **options: Any) -> Any:
    mandate = _checked()
    built = command.pack(
        Workspace(ws), runner, lambda run: mandate, MemoryObservations(), **options
    )
    return built.handlers["run_command"]


def _step(argv: list[str]) -> Any:
    return SimpleNamespace(id="s1", arguments={"argv": argv})


def test_a_host_may_have_its_runner_called_inline_on_the_drive_s_thread(ws, monkeypatch):
    here = threading.get_ident()
    bounded = _Where()
    assert _handle(ws, bounded)(None, None, _step(CHECK), None)["exit_code"] == 0
    assert bounded.threads and bounded.threads[0] != here  # the default: a thread of its own
    # The reference host always waits bounded.
    reference = _Where()
    model = ScriptedModel([say("actions", RUN_CHECK), finish("actions")], CAPS)
    run_objective(OBJECTIVE, workspace=ws, model=model, mandate=_checked(), runner=reference)
    assert reference.threads and here not in reference.threads

    def no_wait(done: threading.Event, seconds: float) -> bool:
        raise AssertionError("an inline runner is not waited for")

    monkeypatch.setattr(command, "_wait", no_wait)
    inline = _Where()
    handle = _handle(ws, inline, bounded=False, remaining=lambda: 0.0)
    for _ in range(2):  # no wait bound, no "runner busy" state
        assert handle(None, None, _step(CHECK), None)["exit_code"] == 0
    assert inline.threads == [here, here]
    assert id(inline) not in command._IN_FLIGHT


def test_an_inline_runner_is_still_checked_and_clipped(ws):
    class Malformed(ScriptedRunner):
        def run(self, workspace: Any, request: Any, *, writes_allowed: Any) -> Any:
            return "ok"

    with pytest.raises(command.RunnerContractViolation, match="malformed result"):
        _handle(ws, Malformed(), bounded=False)(None, None, _step(CHECK), None)
    protected = ScriptedRunner({CHECK_LINE: {"direct": [".git/config"]}})
    with pytest.raises(command.RunnerContractViolation, match="the mandate refuses"):
        _handle(ws, protected, bounded=False)(None, None, _step(CHECK), None)
    loud = ScriptedRunner({CHECK_LINE: {"output": "x" * (command.MAX_OUTPUT_CHARS + 10)}})
    observations = MemoryObservations()
    mandate = _checked()
    handle = command.pack(
        Workspace(ws), loud, lambda run: mandate, observations, bounded=False
    ).handlers["run_command"]
    ref = handle(None, None, _step(CHECK), None)["observation"]
    assert "characters of output omitted" in observations.read(ref, 0, observations.size(ref))


def test_ctrl_c_inside_an_inline_runner_asks_it_to_stop_and_goes_on(ws):
    class Stoppable(ScriptedRunner):
        def __init__(self, failing: bool = False) -> None:
            super().__init__()
            self.stopped = False
            self.failing = failing

        def interrupt(self) -> None:
            self.stopped = True
            if self.failing:
                raise RuntimeError("could not reach the job")

        def run(self, workspace: Any, request: Any, *, writes_allowed: Any) -> CommandResult:
            raise KeyboardInterrupt  # the person's interrupt, arriving inside the runner

    runner = Stoppable()
    with pytest.raises(KeyboardInterrupt):
        _handle(ws, runner, bounded=False)(None, None, _step(CHECK), None)
    assert runner.stopped and runner.interrupted
    failing = Stoppable(failing=True)  # a stop that fails does not hide the interrupt
    with pytest.raises(KeyboardInterrupt):
        _handle(ws, failing, bounded=False)(None, None, _step(CHECK), None)
    assert failing.stopped

    class Plain(ScriptedRunner):
        def run(self, workspace: Any, request: Any, *, writes_allowed: Any) -> CommandResult:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):  # a runner that cannot be asked to stop
        _handle(ws, Plain(), bounded=False)(None, None, _step(CHECK), None)


def test_the_evidence_and_the_command_records_stay_bounded():
    state = native._State(mode="actions")
    for n in range(native._MAX_CHANGED + 5):
        native._changed(state, [f"f{n}.py"], n)
    assert len(state.changed) == native._MAX_CHANGED and "f0.py" not in state.changed
    assert native._number_of(state, "nowhere") is None and native._number_of(state, 3) is None
    for n in range(4):
        state.commands[f"c{n}"] = {
            "n": n,
            "line": f"make t{n}",
            "status": "completed",
            "exit": n,
            "content": 0,
        }
    state.commands["c9"] = {"n": 9, "line": "t", "status": "failed", "content": 0}
    state.commands["c8"] = {"n": 8, "line": "u", "status": "completed", "timed_out": True}
    state.commands["c7"] = {"n": 7, "line": "v", "status": "completed", "exit": None}
    full = "\n".join(native._evidence_parts(state, 10_000))
    assert '"t": failed to run' in full and '"u": timed out' in full and '"v": stopped' in full
    # Too little room: the oldest command results go first, then their heading; the files
    # line keeps its newest files, whole, and says how many more there are.
    small = native._evidence_parts(state, 400)
    assert native._size(small) <= 400 and small[1].startswith("Files this run changed")
    assert '"f54.py" (#54)' in small[1] and '"f5.py" (#5)' not in small[1]
    assert small[1].endswith("more)")
    assert "Last result of each command:" not in small
    # A passed check on the current content has room first; it needs the host's check line.
    state.commands["check"] = {"n": 60, "line": "make check", "status": "completed", "exit": 0}
    state.commands["check"]["content"] = state.content
    assert "passed" not in "\n".join(native._evidence_parts(state, 10_000))
    tight = native._evidence_parts(state, 400, ["make", "check"])
    assert native._size(tight) <= 400 and "passed on the current content" in tight[-1]
    assert native._evidence_parts(state, 10, ["make", "check"]) == []
    only_files = native._State(mode="actions", changed={"a.py": 1})
    assert native._evidence_parts(only_files, 70) == []


def _decider(**options: Any) -> NativeDecider[Any, Any]:
    return NativeDecider(
        objective=OBJECTIVE,
        model=ScriptedModel([], CAPS),
        catalog=ActionCatalog(GRANTABLE_TOOLS, options.pop("descriptors", ())),
        sink=None,  # type: ignore[arg-type]
        checkpoints=MemoryCheckpoints(),
        observations=options.pop("observations", MemoryObservations()),
        **options,
    )


def test_command_identities_and_results_that_are_not_evidence():
    def boom() -> Any:
        raise OSError("no view")

    decider = _decider(check=CHECK, workspace=boom)
    assert decider._current_view() is None  # a probe that fails gives no view
    line = decider._command_identity(Proposal("run_command", {"command": "make test"}))
    assert line == {"command": "make test"}
    extra = decider._command_identity(Proposal("run_command", {"argv": CHECK, "cwd": "src"}))
    assert "check" not in extra and "cwd=src" in extra["command"]
    assert decider._command_identity(Proposal("run_command", {"argv": CHECK}))["check"] is True
    assert decider._command_identity(Proposal("read_file", {"path": "x"})) == {}
    state = native._State(mode="actions")
    refs = {"workspace_changed": "listed", "changed_count": 0, "deleted_count": 0}
    custom = {"n": 1, "name": "custom_tool", "status": "completed"}
    decider._track_command(state, {"name": "custom_tool"}, custom, refs)
    assert state.commands == {}  # a result with no command line is not evidence
    for n in range(25):
        decider._track_command(
            state,
            {"name": "run_command", "command": f"make {n}"},
            {"n": n, "name": "run_command", "status": "completed"},
            {**refs, "exit_code": 0},
        )
    assert len(state.commands) == 20 and "make 0" not in state.commands


def test_reads_beside_actions_that_do_not_fit_are_named_and_a_fenced_reply_holds_one():
    from test_round5 import _probe

    observations = MemoryObservations()
    ref = observations.put("x" * 5_000)
    descriptors = [_probe(0, "Reads."), _probe(1, "Reads.")]
    decider = _decider(observations=observations, descriptors=descriptors)
    decider._pending = [{"name": "read_observation", "ref": ref}]
    (shown,) = decider._pending_reads(1_000)
    assert "not shown to fit the context" in shown and len(shown) < 1_000
    assert decider._pending_reads(100) == []
    two = ModelReply(
        '{"actions": [{"name": "probe_0", "arguments": {}}, {"name": "probe_1", "arguments": {}}]}'
    )
    by_name = {descriptor.name: descriptor for descriptor in descriptors}
    with pytest.raises(native.ReplyProblem, match="at most 1"):
        decider._usable(native._State(mode=native.MODE_FENCED), two, by_name)
