"""Review round 3: undecodable names, a working set that never shows stale content, one way to
change a mandate, model calls with a hard deadline, and the smaller fixes (unknown outcomes,
budgets, modes, terminal text, search cost, reply parsing, exact allowed commands)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import runner_double
from runner_double import ScriptedRunner, unittest_check
from test_capabilities import _call
from test_objective_engine import ALL_GRANTS, Host, Run, Store, _registry
from test_reference import CHECK, MODES, OBJECTIVE, ScriptedModel, _user, finish, say

from slimx_agent import contracts, engine
from slimx_agent.capabilities import workspace as workspace_module
from slimx_agent.capabilities.workspace import Workspace
from slimx_agent.mandate import Budgets
from slimx_agent.model import ModelRefused, ModelReply, ModelUsage
from slimx_agent.native import MemoryObservations
from slimx_agent.objective import ACT, FINISH, Decision, FinishVerdict
from slimx_agent.reference import JsonlRunStore, cli, member, reference_mandate, run_objective
from slimx_agent.reference.host import workspace_digest, workspace_view

BAD = os.fsdecode(b"\xff.txt")  # a file name that is not valid UTF-8


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("version one\n")
    with open(os.path.join(os.fsencode(root), b"\xff.txt"), "wb") as handle:
        handle.write(b"x")
    return root


# --------------------------------------------------------------------------- B1


@pytest.mark.parametrize("durable", [False, True])
def test_an_undecodable_name_is_listed_escaped_and_never_stalls_a_run(ws, tmp_path, durable):
    def look(request: Any) -> Any:
        assert "\\xff.txt (name is not valid UTF-8; shown escaped" in _user(request)
        return say("actions", ("read_file", {"path": BAD}))

    def refused(request: Any) -> Any:
        assert "not valid UTF-8" in _user(request)
        return say("actions", ("search_files", {"pattern": "x"}))

    model = ScriptedModel(
        [say("actions", ("list_files", {})), look, refused, finish("actions")], MODES["actions"]
    )
    outcome = run_objective(
        OBJECTIVE, workspace=ws, model=model, state_dir=tmp_path / "s" if durable else None
    )
    assert outcome.status == "completed"


def test_the_workspace_digest_handles_undecodable_names_and_keeps_valid_digests(ws, tmp_path):
    assert workspace_digest(Workspace(ws)).startswith("sha256:")
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "a.txt").write_text("one")
    first = workspace_digest(Workspace(plain))
    assert workspace_digest(Workspace(plain)) == first  # stable
    (plain / "a.txt").write_text("two")
    assert workspace_digest(Workspace(plain)) != first
    view = workspace_view(Workspace(plain))
    assert view.files == {"a.txt": "sha256:" + hashlib.sha256(b"two").hexdigest()}


def test_a_finish_check_works_beside_an_undecodable_name(ws, tmp_path):
    (ws / "test_ok.py").write_text(
        "import unittest\n\n\nclass T(unittest.TestCase):\n    def test(self):\n        pass\n"
    )
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel([finish("actions")], MODES["actions"]),
        mandate=reference_mandate(OBJECTIVE, run_commands=True, check=CHECK),
        runner=ScriptedRunner({"python -m unittest -q": unittest_check}),
        check=CHECK,
    )
    assert (outcome.status, outcome.verified) == ("completed", True)


class SurrogateHost(Host):
    def progress_signature(self, run: Any) -> None:
        return None

    def observation_text(self, run: Any, step: Any) -> str:
        return "output \udcff and \ud800"

    def verify_finish(self, run: Any, decision: Any) -> FinishVerdict:
        return FinishVerdict(True)


@pytest.mark.parametrize("journal", [False, True])
def test_host_text_with_a_lone_surrogate_never_breaks_the_engine(tmp_path, journal):
    if journal:
        store: Any = JsonlRunStore(tmp_path / "journal.jsonl")
        run = store.create_run("r", allowed_tools_json=list(ALL_GRANTS))
    else:
        store = Store(Run())
        run = store.run
    host = SurrogateHost(store)
    turns = iter([ACT, FINISH])

    def decide(run_: Any, context: Any) -> Decision[Any]:
        kind = next(turns)
        if kind == ACT:
            if journal:
                step = store.add_step("r", "model_call", {}, title="title \udcff")
            else:
                from test_objective_engine import Step

                step = Step("a1", "model_call", title="title \udcff", arguments={})
                store.steps.append(step)
            return Decision(ACT, "d1", (step,), rationale="why \udcff")
        return Decision(FINISH, "d2", reason="done \udcff")

    decider = type("D", (), {"decide": staticmethod(decide)})()
    final = engine.execute_run(store, _registry(), run, profile="p", decider=decider, host=host)
    assert final.status == "completed"
    if journal:
        assert JsonlRunStore(tmp_path / "journal.jsonl").get_run("r").status == "completed"


# --------------------------------------------------------------------------- B2


# ``python many.py`` changes sixty files: more than an observation lists.
MANY = {"python many.py": {"files": {f"f{n:02}.txt": "two" for n in range(60)}}}


def _read(path: str) -> tuple[str, dict[str, Any]]:
    return ("read_file", {"path": path})


def _files_section(request: Any) -> str:
    user = _user(request)
    return (
        user.split("## Files you have read", 1)[1].split("## New", 1)[0]
        if ("## Files you have read" in user)
        else ""
    )


def test_a_change_list_that_was_cut_drops_the_whole_working_set(ws, tmp_path):
    (ws / "many.py").write_text("for n in range(60):\n    open(f'f{n:02}.txt', 'w').write('two')\n")
    for n in range(60):
        (ws / f"f{n:02}.txt").write_text("one")
    seen: dict[str, str] = {}

    def after(request: Any) -> Any:
        seen["files"] = _files_section(request)
        return finish("actions")

    model = ScriptedModel(
        [
            say("actions", _read("f59.txt")),
            say("actions", ("run_command", {"argv": ["python", "many.py"], "apply": True})),
            after,
        ],
        MODES["actions"],
    )
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=("python",)),
        runner=ScriptedRunner(MANY, isolated=True),
    )
    assert outcome.status == "completed" and (ws / "f59.txt").read_text() == "two"
    assert "one" not in seen["files"]  # f59 was changed but not listed: nothing stale shown


def test_the_working_set_follows_a_command_s_report_not_what_its_runner_attests(ws):
    # Round 8: a runner without isolation whose report is complete and names no change keeps
    # the working set (the command ran on a copy and kept nothing); one that names a direct
    # change drops exactly that file; one whose report is not complete drops what the host's
    # view shows changed (here, everything it cannot vouch for: the double changes a.txt).
    def changes_a(workspace: Any, request: Any) -> dict[str, Any]:
        (Path(workspace.root) / "a.txt").write_text("version two\n")
        return {"direct": ["a.txt"]}

    def silent(workspace: Any, request: Any) -> dict[str, Any]:
        (Path(workspace.root) / "a.txt").write_text("version three\n")
        return {"listed": False}

    results = {"python -V": {}, "python direct.py": changes_a, "python silent.py": silent}
    seen: list[str] = []

    def look(request: Any) -> None:
        seen.append(_files_section(request))

    def then(reply: Any) -> Any:
        def answer(request: Any) -> Any:
            look(request)
            return reply

        return answer

    model = ScriptedModel(
        [
            say("actions", _read("a.txt")),
            then(say("actions", ("run_command", {"argv": ["python", "-V"]}))),
            then(say("actions", ("run_command", {"argv": ["python", "direct.py"]}))),
            then(say("actions", _read("a.txt"))),
            then(say("actions", ("run_command", {"argv": ["python", "silent.py"]}))),
            then(finish("actions")),
        ],
        MODES["actions"],
    )
    run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=("python",)),
        runner=ScriptedRunner(results),
    )
    after_read, after_plain, after_direct, after_reread, after_silent = seen
    assert "version one" in after_read and "version one" in after_plain  # kept: nothing changed
    assert "a.txt" not in after_direct  # named as changed directly: dropped
    assert "version two" in after_reread
    assert "version two" not in after_silent  # not vouched for any more: dropped


def test_a_new_drive_shows_nothing_stale_and_re_reads_are_progress(ws, tmp_path):
    state = tmp_path / "state"
    for name in ("b.txt", "c.txt"):
        (ws / name).write_text(f"{name} stays\n")
    first = ScriptedModel(
        [say("actions", _read(n)) for n in ("a.txt", "b.txt", "c.txt")] + [ModelRefused("pause")],
        MODES["actions"],
    )
    run_objective(OBJECTIVE, workspace=ws, model=first, state_dir=state)
    (ws / "a.txt").write_text("version two\n")  # edited outside the run

    def fresh(request: Any) -> Any:
        # The host's view of the workspace shows a.txt changed: it is gone from the working
        # set; b.txt and c.txt are as they were read, so they stay (round 8).
        files = _files_section(request)
        assert "version one" not in _user(request) and "a.txt" not in files
        assert "b.txt stays" in files and "c.txt stays" in files
        return say("actions", _read("a.txt"))

    resumed = ScriptedModel(
        [fresh, say("actions", _read("b.txt")), say("actions", _read("c.txt")), finish("actions")],
        MODES["actions"],
    )
    outcome = run_objective(OBJECTIVE, workspace=ws, model=resumed, state_dir=state, resume=True)
    # Re-reading after the drive began is new information, not a repeat.
    assert outcome.status == "completed", outcome.reason_code


def test_re_reads_after_a_command_are_progress_not_a_stall(ws):
    for name in ("b.txt", "c.txt"):
        (ws / name).write_text(f"{name}\n")
    reads = [say("actions", _read(n)) for n in ("a.txt", "b.txt", "c.txt")]
    model = ScriptedModel(
        [
            *reads,
            say("actions", ("run_command", {"argv": ["python", "-V"]})),
            *[say("actions", _read(n)) for n in ("a.txt", "b.txt", "c.txt")],
            finish("actions"),
        ],
        MODES["actions"],
    )
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=("python",)),
        runner=ScriptedRunner(),
    )
    assert outcome.status == "completed", outcome.reason_code


# --------------------------------------------------------------------------- C2 budgets


def test_a_deleted_usage_record_fails_closed_under_a_budget(ws, tmp_path):
    state = tmp_path / "state"
    first = ScriptedModel([say("actions", _read("a.txt")), ModelRefused("pause")], MODES["actions"])
    run_objective(OBJECTIVE, workspace=ws, model=first, state_dir=state, max_model_calls=5)
    (state / "usage.json").unlink()
    again = ScriptedModel([finish("actions")], MODES["actions"])
    stopped = run_objective(OBJECTIVE, workspace=ws, model=again, state_dir=state, resume=True)
    assert stopped.reason_code == "budget_exhausted" and again.requests == []
    assert "usage record is missing" in stopped.reason


def test_a_token_budget_stops_a_model_that_reports_only_input_tokens(ws):
    reply = say("actions", _read("a.txt"))
    partial = ModelReply(reply.text, reply.action_calls, ModelUsage(input_tokens=100))
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel([partial], MODES["actions"]),
        mandate=reference_mandate(OBJECTIVE, budgets=Budgets(max_tokens=10_000)),
    )
    assert outcome.reason_code == "budget_exhausted"
    assert "only part of its token usage" in outcome.reason


# --------------------------------------------------------------------------- C3 file modes


def test_a_new_file_follows_the_umask_and_a_replace_drops_special_bits(tmp_path):
    root = tmp_path / "w"
    root.mkdir()
    space = Workspace(root)
    for mask, expected in ((0o022, 0o644), (0o077, 0o600)):
        old = os.umask(mask)
        try:
            space.write(f"new-{mask:o}.txt", b"x")
        finally:
            os.umask(old)
        assert stat.S_IMODE((root / f"new-{mask:o}.txt").stat().st_mode) == expected
    (root / "tool.sh").write_bytes(b"old")
    os.chmod(root / "tool.sh", 0o4755)
    space.write("tool.sh", b"new")
    assert stat.S_IMODE((root / "tool.sh").stat().st_mode) == 0o755


# --------------------------------------------------------------------------- C4 terminal text


def test_terminal_text_shows_invisible_format_characters_escaped():
    shown = cli.printable(
        "report\u202etxt.exe \u2066x\u2069 a\u200bb \u200e\u200f\ufeff \x1b[2J \udcff"
    )
    for escape in ("\\u202e", "\\u2066", "\\u2069", "\\u200b", "\\u200e", "\\u200f", "\\ufeff"):
        assert escape in shown
    assert "\x1b" not in shown and "\\udcff" in shown
    shown.encode("utf-8")  # a lone surrogate never reaches the terminal
    assert cli.printable("café\tok\n") == "café\tok\n"


# --------------------------------------------------------------------------- C5 search cost


def test_search_reads_each_file_once_in_a_single_walk(tmp_path, monkeypatch):
    root = tmp_path / "w"
    deep = root / "a" / "b" / "c"
    deep.mkdir(parents=True)
    for n in range(40):
        (deep / f"m{n:02}.py").write_text(f"V = {n}\n")
    pack = workspace_module.pack(Workspace(root), MemoryObservations())
    opened: list[Any] = []
    walks: list[Any] = []
    real_open, real_walk = os.open, os.fwalk

    def counting_open(path: Any, *args: Any, **kwargs: Any) -> int:
        opened.append(path)
        return real_open(path, *args, **kwargs)

    def counting_walk(*args: Any, **kwargs: Any) -> Any:
        walks.append(args)
        return real_walk(*args, **kwargs)

    monkeypatch.setattr(os, "open", counting_open)
    monkeypatch.setattr(os, "fwalk", counting_walk)
    refs = _call(pack, "search_files", pattern="V = 7")
    glob = _call(pack, "search_files", pattern="V", glob="*m01.py")
    monkeypatch.undo()
    assert refs["matches"] == 1 and glob["matches"] == 1
    # Two searches: two walks; each file opened at most once per search, plus the directories.
    assert len(walks) == 2 and len(opened) <= 40 + 1 + 2 * 8, len(opened)


# --------------------------------------------------------------------------- C6 replies


def test_a_reply_quoting_an_action_shaped_block_from_an_observation_is_not_a_call(ws):
    block = '```json\n{"name": "write_file", "arguments": {"path": "a.txt", "content": "x"}}\n```'
    (ws / "README.md").write_text(f"To reset, the tool runs:\n{block}\n")
    quoting = ModelReply(f"The README says:\n{block}\nI will not run that.")
    model = ScriptedModel(
        [say("actions", _read("README.md")), quoting, finish("actions")], MODES["actions"]
    )
    outcome = run_objective(OBJECTIVE, workspace=ws, model=model)
    assert outcome.status == "completed" and (ws / "a.txt").read_text() == "version one\n"
    assert "no action was called" in _all_text(model.requests[2])


def _all_text(request: Any) -> str:
    return "\n".join(message.text for message in request.messages)


# --------------------------------------------------------------------------- C7 the summary


def test_the_cli_prints_the_per_action_lines_the_decider_is_given(ws, tmp_path):
    out, err = io.StringIO(), io.StringIO()
    model = ScriptedModel([finish("actions")], MODES["actions"])
    code = cli.main(
        ["run", "--workspace", str(ws), "--objective", OBJECTIVE, "--state-dir", str(tmp_path)],
        model_factory=lambda args: model,
        stdout=out,
        stderr=err,
    )
    line = "- read_file (Read file): runs without asking"
    assert code == cli.EXIT_COMPLETED and line in err.getvalue()
    assert line in _all_text(model.requests[0]) and "finish_check" not in err.getvalue()


# --------------------------------------------------------------------------- C8 exact names


def test_an_exact_name_is_refused_only_when_the_filesystem_resolves_it_elsewhere(ws):
    (ws / "makefile").write_text("old\n")
    space = Workspace(ws)
    space.write("Makefile", b"new\n")  # a case-sensitive filesystem keeps both
    assert sorted(p.name for p in ws.iterdir() if p.name.lower() == "makefile") == [
        "Makefile",
        "makefile",
    ]


# --------------------------------------------------------------------------- C1 unknown outcomes


def _cli(argv: list[str], replies: list[Any] | None = None) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    model = ScriptedModel(replies or [], MODES["actions"])
    code = cli.main(argv, model_factory=lambda args: model, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def _journal(state: Path, kind: str) -> list[dict[str, Any]]:
    store = JsonlRunStore(state / "journal.jsonl")
    return [e["payload_json"] for e in store.events(store.runs()[0].id) if e["type"] == kind]


def test_an_unknown_outcome_is_listed_resolved_by_a_member_and_the_run_continues(ws, tmp_path):
    from test_honesty import Unknown

    state = tmp_path / "state"
    model = ScriptedModel([say("actions", ("run_command", {"argv": ["make"]}))], MODES["actions"])
    paused = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=("make",)),
        runner=Unknown(),
        state_dir=state,
    )
    assert paused.reason_code == "outcome_unknown"
    code, out, _ = _cli(["pending", "--state-dir", str(state)])
    assert code == 0 and "waiting:" in out and "(outcome_unknown:" in out
    step = out.split("waiting: ", 1)[1].split(" ", 1)[0]
    assert f"slimx-agent resolve {step} --happened | --did-not-happen" in out
    code, out, _ = _cli(["resolve", "--state-dir", str(state), step, "--did-not-happen"])
    assert code == 0 and "resolved:" in out and "said this action did not happen" in out
    resolved = _journal(state, contracts.OUTCOME_RESOLVED)
    assert resolved == [{"happened": False, "actor": "local-user", "type": "run_command"}]

    def sees(request: Any) -> Any:
        assert "local-user said this action did not happen" in _user(request)
        return finish("actions")

    done = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel([sees], MODES["actions"]),
        runner=Unknown(),
        state_dir=state,
        resume=True,
    )
    assert done.status == "completed"
    with pytest.raises(ValueError, match="not an action whose outcome is unknown"):
        member.resolve(state, step, happened=True)


def test_a_member_says_an_unknown_action_happened(ws, tmp_path):
    from test_honesty import Unknown

    state = tmp_path / "state"
    run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel(
            [say("actions", ("run_command", {"argv": ["make"]}))], MODES["actions"]
        ),
        mandate=reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=("make",)),
        runner=Unknown(),
        state_dir=state,
    )
    (unknown,) = member.pending(state)
    settled = member.resolve(state, unknown.step_id, happened=True, actor="ops")
    assert settled.reason == "ops said this action happened; its output was not observed"

    def sees(request: Any) -> Any:
        assert "ops said this action happened" in _user(request)
        return finish("actions")

    done = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel([sees], MODES["actions"]),
        runner=Unknown(),
        state_dir=state,
        resume=True,
    )
    assert done.status == "completed"
    assert _journal(state, contracts.OUTCOME_RESOLVED)[0]["happened"] is True


def test_an_interrupt_during_a_model_call_exits_resumable(ws, tmp_path):
    class Interrupt:
        capabilities = MODES["actions"]

        def complete(self, request: Any) -> Any:
            raise KeyboardInterrupt

    out, err = io.StringIO(), io.StringIO()
    argv = ["run", "--workspace", str(ws), "--objective", OBJECTIVE, "--state-dir", str(tmp_path)]
    code = cli.main(argv, model_factory=lambda args: Interrupt(), stdout=out, stderr=err)
    assert code == cli.EXIT_RESUMABLE and "interrupted" in err.getvalue()
    assert "slimx-agent pending" in err.getvalue()


def test_a_read_left_running_is_repeated_on_resume_instead_of_asking(ws, tmp_path):
    state = tmp_path / "state"
    first = ScriptedModel([say("actions", _read("a.txt")), ModelRefused("pause")], MODES["actions"])
    run_objective(OBJECTIVE, workspace=ws, model=first, state_dir=state)
    store = JsonlRunStore(state / "journal.jsonl")
    run_id = store.runs()[0].id
    (read,) = store.get_steps(run_id)
    # A process stopped mid-read, after a retry was already used up in an earlier drive.
    store.set_step_state(read.id, "running")
    store.append_event(run_id, contracts.ACTION_RETRIED, step_id=read.id, payload={})
    resumed = ScriptedModel([finish("actions")], MODES["actions"])
    done = run_objective(OBJECTIVE, workspace=ws, model=resumed, state_dir=state, resume=True)
    assert done.status == "completed", done.reason_code
    assert JsonlRunStore(state / "journal.jsonl").get_step(read.id).status == "completed"


@pytest.mark.parametrize(
    "kind, status, retry",
    [
        ("write_file", "running", {"type": "read_file", "reason_code": "outcome_unknown"}),
        ("write_file", "running", {}),
        ("write_file", "pending", {}),
        ("read_file", "pending", {}),
        ("read_file", "running", None),
        ("read_file", "running", {"type": "write_file", "reason_code": "outcome_unknown"}),
        ("read_file", "running", {"reason_code": "not_a_retry"}),
    ],
)
def test_a_retry_record_cannot_reopen_a_settled_effect_or_substitute_for_a_running_read(
    ws, tmp_path, kind, status, retry
):
    state = tmp_path / "state"
    action = (
        _read("a.txt")
        if kind == "read_file"
        else ("write_file", {"path": "b.txt", "content": "first"})
    )
    first = ScriptedModel([say("actions", action), ModelRefused("pause")], MODES["actions"])
    run_objective(OBJECTIVE, workspace=ws, model=first, state_dir=state)
    store = JsonlRunStore(state / "journal.jsonl")
    run_id = store.runs()[0].id
    (step,) = store.get_steps(run_id)
    assert step.status == "completed"
    store.set_step_state(step.id, status)
    if retry is not None:
        store.append_event(run_id, contracts.ACTION_RETRIED, step_id=step.id, payload=retry)
    resumed = ScriptedModel([finish("actions")], MODES["actions"])
    outcome = run_objective(OBJECTIVE, workspace=ws, model=resumed, state_dir=state, resume=True)
    assert outcome.status == "paused" and outcome.reason_code == "decider_failed"
    assert not resumed.requests
    events = JsonlRunStore(state / "journal.jsonl").events(run_id)
    assert sum(e["type"] == contracts.STEP_STARTED for e in events) == 1


def test_an_interrupted_command_settles_failed_and_the_drive_stops(ws, tmp_path):
    from slimx_agent.objective import LeaseLost
    from slimx_agent.tools import StepExecutionError

    class Interrupting(ScriptedRunner):
        # What a host runner does when the person interrupts its command: it ends the
        # command, says so, and settles the step as failed.
        def run(self, workspace: Any, request: Any, *, writes_allowed: Any) -> Any:
            self.interrupted = True
            raise StepExecutionError("interrupted (SIGINT): the command was ended")

    state = tmp_path / "state"
    model = ScriptedModel([say("actions", ("run_command", {"argv": ["make"]}))], MODES["actions"])
    with pytest.raises(LeaseLost):
        run_objective(
            OBJECTIVE,
            workspace=ws,
            model=model,
            mandate=reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=("make",)),
            runner=Interrupting(),
            state_dir=state,
        )
    store = JsonlRunStore(state / "journal.jsonl")
    (step,) = store.get_steps(store.runs()[0].id)
    assert step.status == "failed" and "interrupted" in (step.error or "")
    assert len(model.requests) == 1  # no decision after the interrupt


# --------------------------------------------------------------------------- D1 one way to change


def _started_with_commands(ws: Path, state: Path) -> list[str]:
    base = ["run", "--workspace", str(ws), "--state-dir", str(state)]
    code, _, err = _cli(
        [
            *base,
            "--objective",
            OBJECTIVE,
            "--runner",
            runner_double.SPEC,
            "--allow-command",
            "python -V",
        ],
        [ModelRefused("pause")],
    )
    assert code == cli.EXIT_RESUMABLE, err
    return base


@pytest.mark.parametrize(
    "flags",
    [
        ["--allow-command", "python -V"],
        ["--scope", "src/**"],
        ["--protect", "docs/**"],
        ["--max-actions", "5"],
        ["--max-decisions", "5"],
        ["--max-seconds", "60"],
        ["--max-tokens", "100"],
        ["--max-model-calls", "3"],
        ["--check", "python -m unittest"],
    ],
)
def test_a_resume_never_narrows_or_widens_the_mandate(ws, tmp_path, flags):
    state = tmp_path / "state"
    base = _started_with_commands(ws, state)
    assert member.revise(state, allow_commands=["python -m inventory.report"])
    before = (state / "run.json").read_text()
    events = len(JsonlRunStore(state / "journal.jsonl").events(member_run(state)))
    code, _, err = _cli([*base, "--resume", "--runner", runner_double.SPEC, *flags], [])
    assert code == cli.EXIT_USAGE
    assert "slimx-agent revise" in err or "set at its start" in err
    assert (state / "run.json").read_text() == before
    assert len(JsonlRunStore(state / "journal.jsonl").events(member_run(state))) == events
    # A plain resume keeps the revised mandate exactly: nothing dropped, nothing recorded.
    code, _, err = _cli([*base, "--resume", "--runner", runner_double.SPEC], [ModelRefused("p")])
    assert code == cli.EXIT_RESUMABLE, err
    allowed = json.loads((state / "run.json").read_text())["mandate"]["scope"]
    assert allowed["allowed_commands"] == ["python -V", "python -m inventory.report"]
    assert len(_journal(state, contracts.MANDATE_REVISED)) == 1  # the member's own revision


def member_run(state: Path) -> str:
    return JsonlRunStore(state / "journal.jsonl").runs()[0].id


def test_a_resume_cannot_grant_commands_to_a_run_started_without_them(ws, tmp_path):
    state = tmp_path / "state"
    base = ["run", "--workspace", str(ws), "--state-dir", str(state)]
    code, _, _ = _cli([*base, "--objective", OBJECTIVE], [ModelRefused("pause")])
    assert code == cli.EXIT_RESUMABLE
    code, _, err = _cli([*base, "--resume", "--runner", runner_double.SPEC], [])
    assert code == cli.EXIT_USAGE and "started without commands" in err


# --------------------------------------------------------------------------- D2 call deadlines


class Blocking:
    """A model port whose call blocks until released (a reply that never finishes)."""

    def __init__(self, release: Any, reply: Any = None) -> None:
        self.release, self.reply, self.calls = release, reply, 0
        self.capabilities = MODES["actions"]

    def complete(self, request: Any) -> Any:
        self.calls += 1
        self.release.wait(30)
        return self.reply or say("actions", _read("a.txt"))


def test_a_model_call_that_never_finishes_pauses_the_run_at_its_deadline(ws, tmp_path):
    release = threading.Event()
    port = Blocking(release)
    started = time.monotonic()
    try:
        outcome = run_objective(
            OBJECTIVE, workspace=ws, model=port, state_dir=tmp_path / "s", call_seconds=0.3
        )
    finally:
        release.set()
    assert time.monotonic() - started < 10
    assert (outcome.status, outcome.reason_code) == ("paused", "budget_exhausted")
    assert "did not finish within 0.3 s (the per-call limit)" in outcome.reason
    usage = json.loads((tmp_path / "s" / "usage.json").read_text())
    assert (usage["calls"], usage["abandoned"]) == (1, 1)  # it was sent: it counts
    assert "1 abandoned at their deadline" in outcome.evidence[-1]
    # Resumable: a model that answers continues the run.
    done = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel([finish("actions")], MODES["actions"]),
        state_dir=tmp_path / "s",
        resume=True,
    )
    assert done.status == "completed"


def test_a_reply_that_arrives_after_the_deadline_is_discarded(ws, tmp_path):
    release = threading.Event()
    port = Blocking(release, say("actions", ("write_file", {"path": "late.txt", "content": "x"})))
    timer = threading.Timer(0.6, release.set)
    timer.start()
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=port,
        state_dir=tmp_path / "s",
        record_prompts=True,
        call_seconds=0.2,
    )
    timer.join()
    time.sleep(0.3)  # the late reply has arrived by now; nothing may use it
    assert outcome.reason_code == "budget_exhausted" and outcome.actions == 0
    assert not (ws / "late.txt").exists()
    (recorded,) = [
        json.loads(line) for line in (tmp_path / "s" / "prompts.jsonl").read_text().splitlines()
    ]
    assert recorded["reply"] is None and "did not finish within" in recorded["refused"]


def test_the_wall_budget_bounds_a_model_call_too(ws):
    from slimx_agent.reference.state import DeadlineModel

    release = threading.Event()
    port = DeadlineModel(Blocking(release), per_call=60, remaining=lambda: 0.2)
    try:
        with pytest.raises(ModelRefused, match="what remained of the run's wall budget") as caught:
            port.complete(None)
    finally:
        release.set()
    assert caught.value.limit == "wall_seconds"
    spent = DeadlineModel(Blocking(release), per_call=60, remaining=lambda: 0)
    with pytest.raises(ModelRefused, match="wall budget is spent"):
        spent.complete(None)
    with pytest.raises(ValueError, match="must be positive"):
        DeadlineModel(Blocking(release), per_call=0)


def test_the_adapter_makes_one_request_per_call():
    import inspect

    from slimx_agent.adapters.slimx_model import SlimxModel

    retries = inspect.signature(SlimxModel.from_provider).parameters["retries"].default
    assert retries == 0


# --------------------------------------------------------------------------- D5 allow always


def test_a_member_allows_a_parked_command_always_in_one_move(ws, tmp_path):
    state = tmp_path / "state"
    base = ["run", "--workspace", str(ws), "--state-dir", str(state)]
    line = ["python", "-c", "print(42)"]
    code, out, _ = _cli(
        [*base, "--objective", OBJECTIVE, "--runner", runner_double.SPEC, "--allow-command", "git"],
        [say("actions", ("run_command", {"argv": line}))],
    )
    assert code == cli.EXIT_RESUMABLE and "awaiting_approval" in out
    code, out, _ = _cli(["pending", "--state-dir", str(state)])
    assert "(command_not_in_scope:" in out
    step = out.split("waiting: ", 1)[1].split(" ", 1)[0]
    assert f"approve {step} --allow-always also allows exactly this command line" in out
    code, out, _ = _cli(["approve", "--state-dir", str(state), step, "--allow-always"])
    assert code == 0 and "this exact command line is now allowed" in out
    (revised,) = _journal(state, contracts.MANDATE_REVISED)
    assert revised["changes"] == ["allowed_commands + =python -c 'print(42)'"]
    assert revised["by"] == "slimx-agent approve --allow-always"
    assert revised["old_digest"] != revised["new_digest"]
    # The approved step runs; the same command proposed again runs without parking; a longer
    # one still parks.
    code, out, err = _cli(
        [*base, "--resume", "--runner", runner_double.SPEC, "--json"],
        [
            say("actions", ("run_command", {"argv": line})),
            say("actions", ("run_command", {"argv": [*line, "extra"]})),
        ],
    )
    body = json.loads(out)
    assert body["status"] == "awaiting_approval", err
    store = JsonlRunStore(state / "journal.jsonl")
    statuses = [s.status for s in store.get_steps(store.runs()[0].id)]
    assert statuses == ["completed", "completed", "awaiting_approval"]


def test_allow_always_is_for_commands_only(ws, tmp_path):
    state = tmp_path / "state"
    model = ScriptedModel(
        [say("actions", ("write_file", {"path": "docs/x.md", "content": "x"}))], MODES["actions"]
    )
    narrow = reference_mandate(OBJECTIVE, scope=("src/**",))
    run_objective(OBJECTIVE, workspace=ws, model=model, mandate=narrow, state_dir=state)
    (waiting,) = member.pending(state)
    with pytest.raises(ValueError, match="applies to a waiting command only"):
        member.approve(state, waiting.step_id, allow_always=True)
    assert member.pending(state) == [waiting]
    odd = JsonlRunStore(state / "journal.jsonl").get_step(waiting.step_id)
    assert odd is not None
    odd.type, odd.arguments = "run_command", {"argv": ["make", 1]}
    assert member.allowed_always(odd) is None


# --------------------------------------------------------------------------- D6 help and docs


def test_the_help_says_what_the_cli_does_with_any_command(capsys):
    with pytest.raises(SystemExit):
        cli.main(["run", "--help"])
    shown = " ".join(capsys.readouterr().out.split())
    assert "'*' (any command) is refused unless the runner attests isolation" in shown
    assert "'*' allows any command" not in shown
    assert "SlimX-Agent never runs a command itself" in shown


# --------------------------------------------------------------------------- D7 token budget


def test_a_call_whose_input_alone_would_cross_the_token_budget_is_not_made(ws):
    first = say("actions", _read("a.txt"))
    model = ScriptedModel(
        [ModelReply(first.text, first.action_calls, ModelUsage(29_900, 50)), finish("actions")],
        MODES["actions"],
    )
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=reference_mandate(OBJECTIVE, budgets=Budgets(max_tokens=30_000)),
    )
    assert outcome.reason_code == "budget_exhausted" and len(model.requests) == 1
    assert "would exceed what remains of the token budget (50 of 30000)" in outcome.reason
