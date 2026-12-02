"""Review round 4: stall detection that sees loops with writes, commands and refusals; a stored
mandate that cannot change unrecorded; edits that keep bytes they do not replace; replies with
text that cannot be written; exact allowed commands that fix the whole invocation; and a model
port that is never shared with a call abandoned at its deadline."""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from typing import Any

import pytest
from runner_double import ScriptedRunner
from test_reference import MODES, OBJECTIVE, ScriptedModel, finish, say

from slimx_agent import contracts
from slimx_agent.capabilities import notes as notes_pack
from slimx_agent.capabilities.command import UNISOLATED_RUN_COMMAND
from slimx_agent.capabilities.workspace import Workspace, WorkspaceError
from slimx_agent.mandate import ASK, AUTO, Budgets, describe_mandate, evaluate
from slimx_agent.model import ActionCall, ModelCapabilities, ModelReply
from slimx_agent.reference import JsonlRunStore, cli, member, reference_mandate, run_objective
from slimx_agent.reference.state import RESTORED

CAPS = ModelCapabilities(native_actions=True, json_mode=True, context_tokens=32_000)


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("alpha\n")
    (root / "b.txt").write_text("beta\n")
    return root


class Cycle:
    """A model that repeats the given calls forever."""

    capabilities = CAPS

    def __init__(self, calls: list[tuple[str, dict[str, Any]]]) -> None:
        self.calls, self.n = calls, 0

    def complete(self, request: Any) -> ModelReply:
        name, arguments = self.calls[self.n % len(self.calls)]
        self.n += 1
        return ModelReply("next", (ActionCall(name, dict(arguments)),))


# What the loops' commands report (no process runs).
COMMANDS = {
    "echo hi": {"exit": 0, "output": "hi\n"},
    "false": {"exit": 1},
    "sh -c 'exit 3'": {"exit": 3},
}


READ_A = ("read_file", {"path": "a.txt"})

# --------------------------------------------------------------------------- R1 stall detection

LOOPS = {
    "reads": ([READ_A, ("read_file", {"path": "b.txt"})], ()),
    "same write and read": (
        [("write_file", {"path": "a.txt", "content": "alpha\n"}), READ_A],
        (),
    ),
    "edit there and back": (
        [
            ("edit_file", {"path": "a.txt", "old_text": "alpha", "new_text": "ALPHA"}),
            ("edit_file", {"path": "a.txt", "old_text": "ALPHA", "new_text": "alpha"}),
        ],
        (),
    ),
    "same command and read": ([("run_command", {"argv": ["echo", "hi"]}), READ_A], ("echo",)),
    "two failing commands": (
        [("run_command", {"argv": ["false"]}), ("run_command", {"argv": ["sh", "-c", "exit 3"]})],
        ("false", "sh"),
    ),
    "same note": ([("record_note", {"kind": "finding", "text": "same"})], ()),
}


@pytest.mark.parametrize("loop", list(LOOPS))
def test_every_loop_stops_within_four_actions(ws, loop):
    calls, commands = LOOPS[loop]
    model = Cycle(calls)
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=reference_mandate(
            OBJECTIVE,
            run_commands=bool(commands),
            allowed_commands=commands,
            budgets=Budgets(max_actions=24, max_decisions=24),
        ),
        runner=ScriptedRunner(COMMANDS) if commands else None,
    )
    assert outcome.status == "paused" and outcome.actions <= 4, (loop, outcome)
    assert outcome.reason_code in ("repeated_action", "no_progress"), outcome.reason_code


def test_a_refused_action_repeated_stops_and_every_resume_stops_again(ws, tmp_path):
    state = tmp_path / "state"
    model = Cycle([("write_file", {"path": "./x.txt", "content": "y"})])
    mandate = reference_mandate(OBJECTIVE, budgets=Budgets(max_actions=24, max_decisions=None))
    outcome = run_objective(OBJECTIVE, workspace=ws, model=model, mandate=mandate, state_dir=state)
    assert (outcome.reason_code, outcome.actions) == ("no_progress", 0)
    assert model.n <= 5  # four, and the one reflection turn (round 8)
    # A resume is not a fresh allowance up to the engine ceiling: the stall rule ends it at once.
    for _ in range(2):
        before = model.n
        again = run_objective(OBJECTIVE, workspace=ws, model=model, state_dir=state, resume=True)
        assert again.reason_code == "no_progress" and model.n - before <= 1


def test_a_command_that_changed_nothing_does_not_make_a_re_read_new(ws):
    # A command whose report is complete names the files it changed: none here, so reading the
    # same file again afterwards is a repeat (three actions), whatever the runner attests; a
    # command whose runner cannot tell lets the re-read count once (four).
    def loop(runner: Any) -> int:
        model = Cycle([READ_A, ("run_command", {"argv": ["echo", "hi"]}), READ_A, READ_A])
        outcome = run_objective(
            OBJECTIVE,
            workspace=ws,
            model=model,
            mandate=reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=("echo",)),
            runner=runner,
        )
        assert outcome.reason_code in ("repeated_action", "no_progress")
        return outcome.actions

    assert loop(ScriptedRunner(COMMANDS, isolated=True)) == 3
    assert loop(ScriptedRunner(COMMANDS)) == 3  # round 8: the report, not the attestation
    cannot_tell = {**COMMANDS, "echo hi": {**COMMANDS["echo hi"], "listed": False}}
    assert loop(ScriptedRunner(cannot_tell)) == 4


def test_a_re_read_after_a_real_change_is_still_progress(ws):
    model = ScriptedModel(
        [
            say("actions", READ_A),
            say("actions", ("edit_file", {"path": "a.txt", "old_text": "alpha", "new_text": "x"})),
            say("actions", ("edit_file", {"path": "a.txt", "old_text": "x", "new_text": "alpha"})),
            say("actions", READ_A),  # the same content as the first read, after real changes
            finish("actions"),
        ],
        MODES["actions"],
    )
    assert run_objective(OBJECTIVE, workspace=ws, model=model).status == "completed"


def test_an_identical_note_is_not_kept_twice():
    from types import SimpleNamespace

    notebook = notes_pack.MemoryNotebook()
    handle = notes_pack.pack(notebook).handlers["record_note"]
    note = {"kind": "finding", "text": "same"}
    first = handle(None, None, SimpleNamespace(id="s1", arguments=note), None)
    second = handle(None, None, SimpleNamespace(id="s2", arguments=note), None)
    other = handle(None, None, SimpleNamespace(id="s3", arguments={**note, "text": "new"}), None)
    assert first == second == {"note": "s1"} and other == {"note": "s3"}
    assert [n.key for n in notebook.notes()] == ["s1", "s3"]


# --------------------------------------------------------------------------- R2 the stored mandate


def _parked(ws: Path, state: Path) -> None:
    model = ScriptedModel(
        [say("actions", ("write_file", {"path": "docs/x.md", "content": "hi"}))], MODES["actions"]
    )
    narrow = reference_mandate(OBJECTIVE, scope=("src/**",))
    outcome = run_objective(OBJECTIVE, workspace=ws, model=model, mandate=narrow, state_dir=state)
    assert outcome.status == "awaiting_approval"


def _events(state: Path, kind: str) -> list[dict[str, Any]]:
    store = JsonlRunStore(state / "journal.jsonl")
    return [e["payload_json"] for e in store.events(store.runs()[0].id) if e["type"] == kind]


def _widen(state: Path) -> None:
    """Edit run.json outside slimx-agent, the way a process that can write there might."""
    config = json.loads((state / "run.json").read_text())
    config["mandate"]["scope"]["file_globs"] = ["**"]
    config["mandate"]["scope"]["protected_paths"] = []
    (state / "run.json").write_text(json.dumps(config))


def _strip_journal(state: Path, *keys: str) -> None:
    """Make the journal look as an earlier version wrote it: without ``keys`` on any event."""
    journal = state / "journal.jsonl"
    lines = []
    for line in journal.read_text().splitlines():
        entry = json.loads(line)
        if entry["kind"] == "event":
            for key in keys:
                (entry["record"].get("payload_json") or {}).pop(key, None)
        lines.append(json.dumps(entry, sort_keys=True))
    journal.write_text("\n".join(lines) + "\n")


def test_a_stored_mandate_edited_outside_slimx_agent_is_restored_from_the_journal(ws, tmp_path):
    # Round 6 (S2): the journal is the record, so an edit it cannot explain is undone (and said),
    # never adopted.
    state = tmp_path / "state"
    _parked(ws, state)
    (created,) = _events(state, contracts.RUN_CREATED)
    assert created["state_digest"].startswith("sha256:") and created["mandate_digest"]
    original = json.loads((state / "run.json").read_text())
    assert created["config"] == original
    _widen(state)
    hook = ("write_file", {"path": ".git/hooks/pre-commit", "content": "#!/bin/sh\n"})
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel([say("actions", hook)], MODES["actions"]),
        state_dir=state,
        resume=True,
    )
    assert outcome.evidence[0] == RESTORED
    assert json.loads((state / "run.json").read_text()) == original
    assert not (ws / ".git").exists() and not (ws / "docs" / "x.md").exists()
    _widen(state)
    notices: list[str] = []
    member.revise(state, protect=["x/**"], notices=notices)
    assert notices == [RESTORED]
    assert json.loads((state / "run.json").read_text())["mandate"]["scope"]["file_globs"] == [
        "src/**"
    ]
    _widen(state)
    out, err = io.StringIO(), io.StringIO()
    argv = ["run", "--workspace", str(ws), "--state-dir", str(state), "--resume"]
    cli.main(argv, model_factory=lambda args: ScriptedModel([], CAPS), stdout=out, stderr=err)
    assert "the copy was rewritten from the journal" in err.getvalue()
    assert json.loads((state / "run.json").read_text())["mandate"]["scope"]["file_globs"] == [
        "src/**"
    ]


def test_an_edit_a_digest_only_journal_cannot_explain_is_refused(ws, tmp_path):
    # A run journaled by an earlier version records the digest but not the configuration.
    state = tmp_path / "state"
    _parked(ws, state)
    _strip_journal(state, "config")
    _widen(state)
    hook = ("write_file", {"path": ".git/hooks/pre-commit", "content": "#!/bin/sh\n"})
    with pytest.raises(ValueError, match="changed outside slimx-agent") as refused:
        run_objective(
            OBJECTIVE,
            workspace=ws,
            model=ScriptedModel([say("actions", hook)], MODES["actions"]),
            state_dir=state,
            resume=True,
        )
    assert "slimx-agent revise" in str(refused.value)
    assert not (ws / ".git").exists() and not (ws / "docs" / "x.md").exists()
    with pytest.raises(ValueError, match="changed outside slimx-agent"):
        member.revise(state, protect=["x/**"])
    out, err = io.StringIO(), io.StringIO()
    argv = ["run", "--workspace", str(ws), "--state-dir", str(state), "--resume"]
    code = cli.main(
        argv, model_factory=lambda args: ScriptedModel([], CAPS), stdout=out, stderr=err
    )
    assert code == cli.EXIT_USAGE and "changed outside slimx-agent" in err.getvalue()


def test_member_revisions_record_the_new_state_and_the_run_resumes_under_it(ws, tmp_path):
    state = tmp_path / "state"
    _parked(ws, state)
    member.revise(state, scope=["**"], budgets={"max_actions": 30})
    (revised,) = _events(state, contracts.MANDATE_REVISED)
    (budget,) = _events(state, contracts.BUDGET_REVISED)
    assert revised["state_digest"] == budget["state_digest"]
    done = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel([finish("actions")], MODES["actions"]),
        state_dir=state,
        resume=True,
    )
    assert done.status == "completed" and (ws / "docs" / "x.md").read_text() == "hi"
    assert _events(state, contracts.RUN_RESUMED)[-1]["state_digest"] == revised["state_digest"]


def test_a_run_whose_journal_records_no_state_digest_still_resumes(ws, tmp_path):
    # Created before the digest was recorded: accepted, and recorded from now on.
    state = tmp_path / "state"
    _parked(ws, state)
    _strip_journal(state, "state_digest", "config")
    assert not _events(state, contracts.RUN_CREATED)[0].get("state_digest")
    done = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel([finish("actions")], MODES["actions"]),
        state_dir=state,
        resume=True,
    )
    assert done.status in ("completed", "awaiting_approval")
    assert _events(state, contracts.RUN_RESUMED)[-1]["state_digest"].startswith("sha256:")


# --------------------------------------------------------------------------- R3 edits keep bytes


def test_an_edit_keeps_every_byte_outside_its_replacement(tmp_path):
    from slimx_agent.capabilities import workspace as workspace_pack
    from slimx_agent.native import MemoryObservations

    root = tmp_path / "w"
    root.mkdir()
    (root / "l1.txt").write_bytes(b"caf\xe9\nline2\n")
    observations = MemoryObservations()
    pack = workspace_pack.pack(Workspace(root), observations)

    def call(name: str, **arguments: Any) -> dict[str, Any]:
        from types import SimpleNamespace

        step = SimpleNamespace(id="s1", type=name, arguments=arguments)
        return pack.handlers[name](None, None, step, None)

    refs = call("edit_file", path="l1.txt", old_text="line2", new_text="line3")
    assert (root / "l1.txt").read_bytes() == b"caf\xe9\nline3\n"
    assert "caf�" in observations.read(refs["observation"], 0, 10_000)
    with pytest.raises(WorkspaceError, match="read_file shows as U\\+FFFD"):
        call("edit_file", path="l1.txt", old_text="caf�", new_text="cafe")
    shown = observations.read(call("read_file", path="l1.txt")["observation"], 0, 10_000)
    assert "caf�" in shown
    with pytest.raises(WorkspaceError, match="not valid Unicode"):
        call("write_file", path="x.txt", content="a\udcffb")
    with pytest.raises(WorkspaceError, match="not valid Unicode"):
        call("edit_file", path="l1.txt", old_text="line3", new_text="a\udcffb")
    assert (root / "l1.txt").read_bytes() == b"caf\xe9\nline3\n" and not (root / "x.txt").exists()


# --------------------------------------------------------------------------- R4 unencodable text


@pytest.mark.parametrize("durable", [False, True])
def test_a_lone_surrogate_in_proposed_arguments_is_a_reply_to_repair(ws, tmp_path, durable):
    bad = ModelReply("w", (ActionCall("write_file", {"path": "x.txt", "content": "a\udcffb"}),))

    def repaired(request: Any) -> ModelReply:
        assert "not valid Unicode" in "\n".join(m.text for m in request.messages)
        return finish("actions")

    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel([bad, repaired], MODES["actions"]),
        state_dir=tmp_path / "s" if durable else None,
    )
    assert outcome.status == "completed" and not (ws / "x.txt").exists()


# --------------------------------------------------------------------------- R5 allow-always


def test_allow_always_refuses_a_command_parked_for_another_reason(ws, tmp_path):
    state = tmp_path / "state"
    fetch = ("run_command", {"argv": ["echo", "hi"], "network": "fetch"})
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel([say("actions", fetch)], MODES["actions"]),
        mandate=reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=("echo",)),
        runner=ScriptedRunner(COMMANDS),
        state_dir=state,
    )
    (waiting,) = outcome.asked
    assert waiting.reason_code == "destination_not_in_scope"
    before = (state / "run.json").read_text()
    with pytest.raises(ValueError, match="waits for: .*destination_not_in_scope"):
        member.approve(state, waiting.step_id, allow_always=True)
    assert (state / "run.json").read_text() == before
    assert member.pending(state)[0].step_id == waiting.step_id
    out = io.StringIO()
    cli.main(["pending", "--state-dir", str(state)], stdout=out, stderr=io.StringIO())
    assert "--allow-always" not in out.getvalue()


# --------------------------------------------------------------------------- R6 exact invocation


def test_an_exact_entry_admits_only_the_exact_invocation():
    mandate = reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=("=python -V",))
    prefix = reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=("python",))
    grants = contracts.GRANTABLE_TOOLS

    def verdict(arguments: dict[str, Any], under: Any = mandate) -> tuple[str, str]:
        found = evaluate(UNISOLATED_RUN_COMMAND, arguments, under, run_grants=grants)
        return found.decision, found.reason_code

    argv = ["python", "-V"]
    assert verdict({"argv": argv})[0] == AUTO
    assert verdict({"argv": argv, "cwd": "."})[0] == AUTO
    assert verdict({"argv": argv, "env": {"PYTEST_ADDOPTS": "-p x"}}) == (
        ASK,
        "command_not_in_scope",
    )
    assert verdict({"argv": argv, "cwd": "src"}) == (ASK, "command_not_in_scope")
    # apply stays with the mandate's write verdict, not the command entry.
    assert verdict({"argv": argv, "apply": True})[0] == AUTO
    # A prefix entry is unchanged: it admits added options and settings.
    assert verdict({"argv": argv, "env": {"X": "1"}}, prefix)[0] == AUTO
    assert "no added environment, run from the workspace root" in describe_mandate(mandate)
    from slimx_agent.actions import command_allowed

    assert not command_allowed("python -V", ["=", ""])  # an empty entry admits nothing


def test_an_undecodable_name_never_reaches_a_handler_and_the_workspace_refuses_it(tmp_path):
    import os

    root = tmp_path / "w"
    root.mkdir()
    name = os.fsdecode(b"\xff.txt")
    with pytest.raises(WorkspaceError, match="not valid UTF-8"):
        Workspace(root).read(name, 10)
    # A model cannot even propose it: the argument is not valid Unicode, a reply problem.
    from slimx_agent.native.parse import MODE_ACTIONS, ReplyProblem, parse_reply

    reply = ModelReply("", (ActionCall("read_file", {"path": name}),))
    with pytest.raises(ReplyProblem, match="not valid Unicode"):
        parse_reply(MODE_ACTIONS, reply)


def test_the_meter_adds_a_reported_cost():
    from slimx_agent.model import ModelUsage
    from slimx_agent.reference.state import UsageMeter

    meter = UsageMeter()
    meter.add(ModelReply("", (), ModelUsage(1, 2, 0.5)))
    meter.add(ModelReply("", (), ModelUsage(1, 2, 0.25)))
    assert (meter.calls, meter.tokens, meter.cost) == (2, 6, 0.75)


# --------------------------------------------------------------------------- R7 a busy port


class Blocking:
    """A model port whose call blocks until released."""

    capabilities = MODES["actions"]

    def __init__(self, release: threading.Event) -> None:
        self.release, self.calls = release, 0

    def complete(self, request: Any) -> ModelReply:
        self.calls += 1
        self.release.wait(30)
        return finish("actions")


def test_a_port_with_an_abandoned_call_in_flight_is_not_shared(ws, tmp_path):
    release = threading.Event()
    port = Blocking(release)
    try:
        first = run_objective(OBJECTIVE, workspace=ws, model=port, call_seconds=0.2)
        assert "did not finish within" in first.reason
        second = run_objective(OBJECTIVE, workspace=ws, model=port, call_seconds=0.2)
        assert second.reason_code == "budget_exhausted" and port.calls == 1
        assert "still in flight" in second.reason and "new process" in second.reason
    finally:
        release.set()
    for _ in range(100):  # once released, the abandoned call ends and the port is free again
        if not _calls_in_flight():
            break
        threading.Event().wait(0.05)
    third = run_objective(OBJECTIVE, workspace=ws, model=port, call_seconds=5)
    assert third.status == "completed" and port.calls == 2


def _calls_in_flight() -> bool:
    return any(thread.name == "slimx-agent-model-call" for thread in threading.enumerate())


def test_a_transport_error_pauses_the_run_resumably(ws, tmp_path):
    class Broken:
        capabilities = CAPS

        def complete(self, request: Any) -> ModelReply:
            raise ConnectionError("connection reset")

    state = tmp_path / "state"
    outcome = run_objective(OBJECTIVE, workspace=ws, model=Broken(), state_dir=state)
    assert outcome.status == "paused" and outcome.resumable
    assert outcome.reason_code == "decider_error"
    done = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel([finish("actions")], MODES["actions"]),
        state_dir=state,
        resume=True,
    )
    assert done.status == "completed"
