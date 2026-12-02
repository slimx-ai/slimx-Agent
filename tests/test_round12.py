"""Review round 12: another process writing under ``.git`` while a command runs is not a change
the command made, and a failing finish check runs at most three times in a row on the same
content."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import example_runner
from runner_double import ScriptedRunner
from test_reference import CHECK, MODES, OBJECTIVE, ScriptedModel, finish, say

from slimx_agent.capabilities.workspace import Workspace
from slimx_agent.model import ModelReply
from slimx_agent.objective import Decision
from slimx_agent.reference import (
    InMemoryRunStore,
    JsonlRunStore,
    ReferenceHost,
    reference_mandate,
    run_objective,
)
from slimx_agent.reference import run as run_module
from slimx_agent.reference.host import MAX_CHECK_RUNS, WorkspaceTooLarge
from slimx_agent.reference.state import FileObservations

CAPS = MODES["actions"]


def _steps(state: Path) -> list[Any]:
    store = JsonlRunStore(state / "journal.jsonl")
    return store.get_steps(store.runs()[0].id)


def test_a_lock_file_another_process_takes_under_git_is_not_a_direct_change(tmp_path):
    # Another process (git, an IDE) creates and removes `.git/index.lock` while a command runs:
    # only the directory's modification time is left behind, which is not a change to report.
    ws = tmp_path / "ws"
    (ws / ".git").mkdir(parents=True)
    (ws / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    lock = ws / ".git" / "index.lock"

    def take_the_lock() -> None:
        time.sleep(0.3)
        lock.write_text("")
        lock.unlink()

    def sleep_while_git_works(request: Any) -> ModelReply:
        threading.Thread(target=take_the_lock, daemon=True).start()
        return say("actions", ("run_command", {"argv": ["sleep", "1"]}))

    model = ScriptedModel([sleep_while_git_works, finish("actions")], CAPS)
    state = tmp_path / "state"
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=["sleep"]),
        runner=example_runner.runner(max_wall_seconds=60),
        state_dir=state,
    )
    assert outcome.status == "completed"
    (step,) = _steps(state)
    assert step.status == "completed" and step.output_refs["direct"] == []


def test_a_failing_check_runs_at_most_three_times_on_the_same_content(tmp_path, monkeypatch):
    # Past the fingerprint's bound (no repeat recognition, no view), a model that alternates a
    # finish with a read, against a check that fails and prints something new each time: the
    # check runs at most three times on the same content, and the stall rule ends the run.
    def too_large(*args: Any) -> Any:
        raise WorkspaceTooLarge("more than the bound")

    monkeypatch.setattr(run_module, "workspace_fingerprint", too_large)
    monkeypatch.setattr(run_module, "workspace_view", too_large)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("alpha\n")
    ticks = iter(range(1_000))
    check = ["make", "check"]
    runner = ScriptedRunner(
        {"make check": lambda workspace, request: {"exit": 1, "output": f"{next(ticks)}\n"}}
    )
    read = say("actions", ("read_file", {"path": "a.txt"}))
    model = ScriptedModel([finish("actions"), read] * 12, CAPS)
    state = tmp_path / "state"
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=reference_mandate(OBJECTIVE, run_commands=True, check=check),
        runner=runner,
        check=check,
        state_dir=state,
        max_model_calls=24,
    )
    assert outcome.reason_code in ("no_progress", "repeated_action", "finish_rejected")
    checks = [s for s in _steps(state) if s.type == "finish_check"]
    assert len(checks) == MAX_CHECK_RUNS
    assert len(model.requests) <= 12


def test_the_bound_counts_failing_checks_in_a_row_on_the_same_content(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("alpha\n")
    store = InMemoryRunStore()
    host = ReferenceHost(
        store,
        reference_mandate(OBJECTIVE, run_commands=True, check=CHECK),
        FileObservations(tmp_path / "o"),
        workspace=Workspace(ws),
        check=CHECK,
    )
    run = store.create_run()
    decisions = (f"d{n}" for n in range(1, 100))

    def finish_and_fail() -> None:
        verdict = host.verify_finish(run, Decision("finish", next(decisions), reason="done"))
        assert verdict.deferred
        *_, check = store.get_steps(run.id)
        store.set_step_state(check.id, "completed", output_refs={"exit_code": 1})

    for _ in range(MAX_CHECK_RUNS):
        finish_and_fail()
    # On the same content, a later finish is rejected on the last result without running it.
    spent = host.verify_finish(run, Decision("finish", "d-spent", reason="done"))
    assert not spent.accepted and not spent.deferred
    assert f"failed {MAX_CHECK_RUNS} times in a row" in spent.reason
    assert len(store.get_steps(run.id)) == MAX_CHECK_RUNS
    # A change runs it again; so does coming back to the earlier content after a check ran on
    # other content, since the runs no longer follow each other on it.
    (ws / "a.txt").write_text("beta\n")
    finish_and_fail()
    (ws / "a.txt").write_text("alpha\n")
    finish_and_fail()
    assert len(store.get_steps(run.id)) == MAX_CHECK_RUNS + 2
    # A check that passes after that verifies the finish.
    assert host.verify_finish(run, Decision("finish", "d-fixed", reason="done")).deferred
    *_, check = store.get_steps(run.id)
    store.set_step_state(check.id, "completed", output_refs={"exit_code": 0})
    assert host.verify_finish(run, Decision("finish", "d-done", reason="done")).accepted
