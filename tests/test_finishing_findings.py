"""Regressions for the five open finishing review findings (offline, disposable workspaces)."""

from __future__ import annotations

import math
from typing import Any

import example_runner
import pytest
from runner_double import ScriptedRunner
from test_reference import CHECK, MODES, OBJECTIVE, ScriptedModel, _user, finish, say
from test_round5 import _context, _decider
from test_round11 import _steps

from slimx_agent import contracts, engine
from slimx_agent.actions import ActionCatalog
from slimx_agent.capabilities.command import CommandRequest, RunnerContractViolation, checked_result
from slimx_agent.capabilities.workspace import Workspace
from slimx_agent.native import MemoryCheckpoints, MemoryObservations
from slimx_agent.native import decider as native
from slimx_agent.objective import Decision, Observation, UntrustedText
from slimx_agent.reference import InMemoryRunStore, ReferenceHost, reference_mandate, run_objective
from slimx_agent.reference.host import finish_check_pack
from slimx_agent.tools import ToolRegistry

CAPS = MODES["actions"]


def _owed(kind: str, text: str = "owed output marker") -> tuple[Any, Any, Any, Any, str]:
    observations, checkpoints = MemoryObservations(), MemoryCheckpoints()
    ref = observations.put(text)
    state = native._State(mode="actions")
    if kind == "observation":
        state.log = [
            {
                "id": "a1",
                "n": 1,
                "name": "probe",
                "status": "completed",
                "ref": ref,
                "size": len(text),
            }
        ]
        state.seen, state.unshown = ["a1"], ["a1"]
    else:
        state.reads = [{"name": "read_observation", "ref": ref}]
    checkpoints.save("r", state.dump())
    model = ScriptedModel([finish("actions")] * 2, CAPS)
    decider = _decider(model, [], observations=observations, checkpoints=checkpoints)
    return decider, model, checkpoints, state, ref


@pytest.mark.parametrize("kind", ["observation", "read"])
def test_omitted_content_stays_owed_until_a_request_carries_it(kind, monkeypatch):
    decider, model, checkpoints, state, _ref = _owed(kind)
    context = _context([])
    core = decider._assemble(context, state, [], [], 10_000).core
    # Enough for all mandatory material, but less than one observation/read header beyond it.
    monkeypatch.setattr(decider, "_budget", lambda: math.ceil(core * 8 / 7) + 10)
    decider.decide("r", context)
    field = "unshown" if kind == "observation" else "reads"
    assert checkpoints.load("r")[field]
    assert "owed output marker" not in _user(model.requests[0])
    monkeypatch.setattr(decider, "_budget", lambda: 48_000)
    decider.decide("r", context)
    assert "owed output marker" in _user(model.requests[1])
    assert checkpoints.load("r")[field] == []


def test_a_read_that_cannot_fit_is_named_and_released(monkeypatch):
    decider, model, checkpoints, _state, ref = _owed("read", "x" * 10_000)
    monkeypatch.setattr(decider, "_budget", lambda: 6_000)
    decider.decide("r", _context([]))
    text = _user(model.requests[0])
    assert ref in text and "not shown to fit the context" in text
    assert checkpoints.load("r")["reads"] == []


def test_omitted_observation_without_a_store_reference_survives(monkeypatch):
    decider, model, checkpoints, _state, _ref = _owed("read")
    state = native._State(mode="actions")
    checkpoints.save("r", state.dump())
    core = decider._assemble(_context([]), state, [], [], 10_000).core
    monkeypatch.setattr(decider, "_budget", lambda: math.ceil(core * 8 / 7) + 10)
    observation = Observation("a1", "probe", "completed", text=UntrustedText("unreferenced marker"))
    decider.decide("r", _context([], observations=(observation,)))
    monkeypatch.setattr(decider, "_budget", lambda: 48_000)
    decider.decide("r", _context([]))
    assert "unreferenced marker" in _user(model.requests[1])
    assert "unshown_text" not in checkpoints.load("r")["log"][0]


def test_only_the_read_results_that_fit_are_acknowledged(monkeypatch):
    observations, checkpoints = MemoryObservations(), MemoryCheckpoints()
    first, second = observations.put("first marker"), observations.put("second marker" * 100)
    state = native._State(
        mode="actions",
        reads=[
            {"name": "read_observation", "ref": first},
            {"name": "read_observation", "ref": second},
        ],
    )
    checkpoints.save("r", state.dump())
    model = ScriptedModel([finish("actions")] * 2, CAPS)
    decider = _decider(model, [], observations=observations, checkpoints=checkpoints)
    pending = decider._pending_reads
    # Competing sections leave room for one of the two requested results.
    monkeypatch.setattr(
        decider, "_pending_reads", lambda budget, *args: pending(min(budget, 400), *args)
    )
    decider.decide("r", _context([]))
    assert "first marker" in _user(model.requests[0])
    assert checkpoints.load("r")["reads"] == [state.reads[1]]
    monkeypatch.setattr(decider, "_pending_reads", pending)
    decider.decide("r", _context([]))
    assert "second marker" in _user(model.requests[1])
    assert checkpoints.load("r")["reads"] == []


@pytest.mark.parametrize("refused", [False, True])
def test_three_unexecuted_checks_do_not_spend_the_execution_cap(tmp_path, refused):
    from slimx_agent.capabilities.command import CommandRefused

    store, observations = InMemoryRunStore(), MemoryObservations()
    workspace = Workspace(tmp_path)
    mandate = reference_mandate(OBJECTIVE, run_commands=True, check=CHECK)
    run = store.create_run(allowed_tools_json=["code_write"] if refused else [])
    runner = ScriptedRunner()
    if refused:

        def decline(workspace, request):
            raise CommandRefused("not ready")

        runner.results["python -m unittest -q"] = decline
    pack = finish_check_pack(workspace, runner, CHECK, observations)
    registry = ToolRegistry()
    pack.register(registry)
    catalog = ActionCatalog(contracts.GRANTABLE_TOOLS, pack.descriptors)
    host = ReferenceHost(store, mandate, observations, workspace=workspace, check=CHECK)

    class Finisher:
        def decide(self, run, context):
            return Decision("finish", f"d{context.iteration}", reason="done")

    def drive():
        return engine.execute_run(
            store, registry, run, decider=Finisher(), host=host, profile=None, catalog=catalog
        )

    drive()
    assert len(store.get_steps(run.id)) == 3
    assert all(s.status == ("failed" if refused else "skipped") for s in store.get_steps(run.id))
    store.update_run(run, allowed_tools_json=["code_write"])
    runner.results.clear()
    drive()
    assert host.verified
    assert [s.status for s in store.get_steps(run.id)][-1] == "completed"
    assert len(store.get_steps(run.id)) == 4


@pytest.mark.parametrize("operation", ["write", "delete"])
def test_partial_apply_names_the_kept_paths_in_run_evidence(tmp_path, monkeypatch, operation):
    ws = tmp_path / "ws"
    ws.mkdir()
    for path in ("a.txt", "b.txt", "c.txt"):
        (ws / path).write_text("old")
    original = getattr(Workspace, operation)

    def failing(self, path, *args, **kwargs):
        if path == "b.txt":
            raise OSError("disk failure")
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(Workspace, operation, failing)
    line = (
        "printf new > a.txt; printf new > b.txt; printf new > c.txt"
        if operation == "write"
        else "rm a.txt b.txt c.txt"
    )
    model = ScriptedModel(
        [
            say("actions", ("read_file", {"path": "a.txt"})),
            say("actions", ("run_command", {"argv": ["sh", "-c", line], "apply": True})),
            finish("actions"),
        ],
        CAPS,
    )
    state = tmp_path / "state"
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=model,
        mandate=reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=["sh"]),
        runner=example_runner.runner(),
        state_dir=state,
    )
    assert outcome.status == "completed"
    result = _steps(state)[1].output_refs
    assert result["applied"] is True
    assert result["changed" if operation == "write" else "deleted"] == ["a.txt"]
    assert result["workspace_changed"] == "unknown"
    shown = _user(model.requests[-1])
    assert 'Files this run changed (newest first): "a.txt"' in shown
    assert "kept in the workspace in part" in shown
    assert "not kept: b.txt, c.txt" in shown and "disk failure" in shown
    assert "## Files you have read" not in shown
    assert (ws / "b.txt").read_text() == (ws / "c.txt").read_text() == "old"


def test_workspace_root_mode_change_is_reported_and_judged(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir(mode=0o700)
    request = CommandRequest(("chmod", "755", str(ws)), "chmod workspace")
    mandate = reference_mandate(OBJECTIVE)
    result = example_runner.runner().run(
        Workspace(ws), request, writes_allowed=mandate.write_verdict
    )
    assert result.direct_changes == (".",)
    assert mandate.write_verdict(["."]) == "out_of_scope"
    with pytest.raises(RunnerContractViolation, match=r"\. \(out_of_scope\)"):
        checked_result(request, result, mandate.write_verdict)


def test_workspace_root_counts_against_the_snapshot_bound(tmp_path):
    from slimx_agent.capabilities.command import CommandRefused

    (tmp_path / "child").mkdir()
    with pytest.raises(CommandRefused, match="too large"):
        example_runner.module()._snapshot(tmp_path, max_files=1, max_bytes=100)


def _repeat_run(ws, state, runner, model, **options):
    return run_objective(
        OBJECTIVE, workspace=ws, state_dir=state, runner=runner, model=model, **options
    )


def test_an_edit_during_the_model_call_revalidates_the_identical_proposal(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    path = ws / "a.txt"
    path.write_text("before")
    runner = ScriptedRunner({"make test": lambda workspace, request: {"output": path.read_text()}})
    command = say("actions", ("run_command", {"argv": ["make", "test"]}))

    def edit(request):
        path.write_text("after")
        return command

    model = ScriptedModel([command, command, edit, finish("actions")], CAPS)
    state = tmp_path / "state"
    _repeat_run(
        ws,
        state,
        runner,
        model,
        mandate=reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=["make"]),
    )
    assert len(runner.requests) == 3
    assert _steps(state)[-1].status == "completed"
    assert "after" in _user(model.requests[-1])


@pytest.mark.parametrize("pause_after", [2, 3, 4])
def test_an_edit_on_resume_clears_stale_repeat_and_reflection_state(tmp_path, pause_after):
    ws = tmp_path / "ws"
    ws.mkdir()
    path = ws / "a.txt"
    path.write_text("before")
    runner = ScriptedRunner({"make test": {"output": "same output"}})
    command = say("actions", ("run_command", {"argv": ["make", "test"]}))
    model = ScriptedModel([command] * 8, CAPS)
    state = tmp_path / "state"
    _repeat_run(
        ws,
        state,
        runner,
        model,
        max_model_calls=pause_after,
        mandate=reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=["make"]),
    )
    ran_before = len(runner.requests)
    path.write_text("after")
    resumed = ScriptedModel([command, finish("actions")], CAPS)
    outcome = _repeat_run(ws, state, runner, resumed, resume=True, max_model_calls=12)
    assert len(runner.requests) == ran_before + 1
    assert outcome.status == "completed"
    assert _steps(state)[-1].status == "completed"


def test_outside_edit_reset_survives_model_budget_pause(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    changed = workspace / "a.txt"
    changed.write_text("before")
    state = tmp_path / "state"
    runner = ScriptedRunner({"make test": {"output": "constant"}})
    command = say("actions", ("run_command", {"argv": ["make", "test"]}))
    first = ScriptedModel([command] * 10, MODES["actions"])
    stalled = run_objective(
        OBJECTIVE,
        workspace=workspace,
        state_dir=state,
        runner=runner,
        model=first,
        mandate=reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=["make"]),
        max_model_calls=20,
    )
    assert stalled.reason_code == "repeated_action"
    assert len(first.requests) == 4
    before = len(runner.requests)

    changed.write_text("after")
    blocked_model = ScriptedModel([command], MODES["actions"])
    blocked = run_objective(
        OBJECTIVE,
        workspace=workspace,
        state_dir=state,
        runner=runner,
        model=blocked_model,
        resume=True,
        max_model_calls=4,
    )
    assert blocked.reason_code == "budget_exhausted"
    assert blocked_model.requests == []

    resumed_model = ScriptedModel([command, finish("actions")], MODES["actions"])
    resumed = run_objective(
        OBJECTIVE,
        workspace=workspace,
        state_dir=state,
        runner=runner,
        model=resumed_model,
        resume=True,
        max_model_calls=20,
    )
    assert len(runner.requests) == before + 1, (
        "the outside edit was already observed, but its stall reset was lost",
        resumed.reason_code,
        len(resumed_model.requests),
        len(runner.requests),
    )
    assert resumed.status == "completed"
