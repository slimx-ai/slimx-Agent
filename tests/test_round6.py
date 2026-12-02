"""Review round 6: the host runner comes from outside the workspace and belongs to the run; the
journal is the record of a run's configuration (``run.json`` is restored from it after a crash);
the package holds a runner to its contract where it cheaply can; a request's size counts a
character outside ASCII as a token; and a cut never leaves an observation fence open."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import runner_double
from runner_double import ScriptedRunner
from test_reference import MODES, OBJECTIVE, ScriptedModel, _cli, finish, say
from test_round5 import NATIVE, Recorder, _context, _decider, _probe, _request_size, _weight

from slimx_agent import contracts
from slimx_agent.capabilities import command
from slimx_agent.capabilities.command import CommandRequest, CommandResult
from slimx_agent.capabilities.workspace import Workspace
from slimx_agent.model import ActionCall, ModelMessage, ModelRefused, ModelReply
from slimx_agent.native import MemoryObservations
from slimx_agent.objective import DeciderBudgetExhausted, Observation
from slimx_agent.reference import JsonlRunStore, cli, member, reference_mandate, run_objective
from slimx_agent.reference import run as run_module
from slimx_agent.reference.run import load_config, settled_config
from slimx_agent.reference.state import RESTORED, config_digest

CAPS = MODES["actions"]


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("alpha\n")
    return root


def _events(state: Path, kind: str) -> list[dict[str, Any]]:
    store = JsonlRunStore(state / "journal.jsonl")
    return [e["payload_json"] for e in store.events(store.runs()[0].id) if e["type"] == kind]


def _commands() -> Any:
    return reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=["echo"])


def _paused(ws: Path, state: Path, **options: Any) -> None:
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel([ModelRefused("pause")], CAPS),
        state_dir=state,
        **options,
    )
    assert outcome.resumable


def _resume(ws: Path, state: Path, *replies: Any, **options: Any) -> Any:
    return run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel(list(replies) or [finish("actions")], CAPS),
        state_dir=state,
        resume=True,
        **options,
    )


# --------------------------------------------------------------------------- S1 the host runner


def test_a_runner_the_agent_could_have_written_is_refused_before_any_of_it_runs(
    ws, tmp_path, monkeypatch
):
    marker = tmp_path / "ran.txt"
    body = f"open({str(marker)!r}, 'w').write('ran')\n\ndef make(root):\n    return None\n"
    (ws / "runner.py").write_text(body)
    (ws / "wspkg").mkdir()
    (ws / "wspkg" / "__init__.py").write_text(body)
    (ws / "wspkg" / "mod.py").write_text(body)
    (ws / "ws_shadow_runner.py").write_text(body)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "link.py").symlink_to(ws / "runner.py")
    (outside / "ws_shadow_runner.py").write_text("def make(root):\n    return None\n")
    files = [f"{ws / 'runner.py'}:make", f"{outside / 'link.py'}:make", f"{ws}/./runner.py:make"]
    # The workspace (or the current directory) ahead of the host's own modules on the path.
    monkeypatch.syspath_prepend(str(outside))
    monkeypatch.syspath_prepend(str(ws))
    for spec in [*files, "wspkg.mod:make", "wspkg:make", "ws_shadow_runner:make"]:
        with pytest.raises(cli.UsageError, match="lies inside the workspace"):
            cli.load_runner(spec, ws)
    assert not marker.exists()  # nothing of it ran
    assert "wspkg" not in sys.modules and "ws_shadow_runner" not in sys.modules
    code, _, err = _cli(
        ["run", "--workspace", str(ws), "--objective", OBJECTIVE, "--state-dir"]
        + [str(tmp_path / "s"), "--runner", files[0], "--allow-command", "echo"],
        [],
    )
    assert code == cli.EXIT_USAGE and "lies inside the workspace" in err
    assert not marker.exists()


def test_a_runner_module_found_outside_the_workspace_loads(ws, tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "ws_host_runner.py").write_text(
        "import runner_double\n\ndef make(root):\n    return runner_double.ScriptedRunner()\n"
    )
    (ws / "ws_host_runner.py").write_text("raise AssertionError('the workspace copy ran')\n")
    monkeypatch.syspath_prepend(str(ws))
    monkeypatch.syspath_prepend(str(outside))  # the host's own module comes first
    try:
        assert isinstance(cli.load_runner("ws_host_runner:make", ws), ScriptedRunner)
    finally:
        sys.modules.pop("ws_host_runner", None)


def test_the_runner_belongs_to_the_run_and_only_a_revision_changes_it(ws, tmp_path):
    state = tmp_path / "s"
    base = ["run", "--workspace", str(ws), "--state-dir", str(state)]
    code, _, _ = _cli(
        [*base, "--objective", OBJECTIVE, "--runner", runner_double.SPEC]
        + ["--allow-command", "echo"],
        [ModelRefused("pause")],
    )
    assert code == cli.EXIT_RESUMABLE and load_config(state)["runner"] == runner_double.SPEC
    (created,) = _events(state, contracts.RUN_CREATED)
    assert created["runner"] == runner_double.SPEC and created["runner_attests_isolation"] is False
    code, _, err = _cli([*base, "--resume", "--runner", runner_double.ISOLATED_SPEC], [])
    assert code == cli.EXIT_USAGE and "slimx-agent revise --runner" in err
    code, out, _ = _cli(
        ["revise", "--state-dir", str(state), "--runner"] + [runner_double.ISOLATED_SPEC]
    )
    assert code == cli.EXIT_COMPLETED
    assert f"revised: runner {runner_double.SPEC} -> {runner_double.ISOLATED_SPEC}" in out
    (revised,) = _events(state, contracts.MANDATE_REVISED)
    assert revised["config"]["runner"] == runner_double.ISOLATED_SPEC
    assert revised["config"]["runner_isolated"] is None  # the next resume records the new claim
    code, _, err = _cli(
        [*base, "--resume", "--runner", runner_double.ISOLATED_SPEC], [finish("actions")]
    )
    assert code == cli.EXIT_COMPLETED and "; it attests isolation." in err
    resumed = _events(state, contracts.RUN_RESUMED)[-1]
    assert resumed["runner_attests_isolation"] is True
    assert resumed["config"]["runner_isolated"] is True


def test_a_runner_that_attested_no_isolation_cannot_claim_it_later_on_its_own(ws, tmp_path):
    state = tmp_path / "state"
    _paused(ws, state, mandate=_commands(), runner=ScriptedRunner(), runner_ref="host:plain")
    (created,) = _events(state, contracts.RUN_CREATED)
    assert created["runner_attests_isolation"] is False
    assert created["config"]["runner_isolated"] is False
    with pytest.raises(ValueError, match="now claims isolation"):
        _resume(ws, state, runner=ScriptedRunner(isolated=True), runner_ref="host:plain")
    with pytest.raises(ValueError, match="revise --runner"):
        _resume(ws, state, runner=ScriptedRunner(isolated=True), runner_ref="host:other")
    assert member.revise(state, runner="host:sandbox") == ["runner host:plain -> host:sandbox"]
    done = _resume(ws, state, runner=ScriptedRunner(isolated=True), runner_ref="host:sandbox")
    assert done.status == "completed"
    assert _events(state, contracts.RUN_RESUMED)[-1]["config"]["runner_isolated"] is True


def test_a_run_whose_host_named_no_runner_records_the_one_it_is_resumed_with(ws, tmp_path):
    state = tmp_path / "state"
    _paused(ws, state, mandate=_commands(), runner=ScriptedRunner())
    assert load_config(state)["runner"] is None
    done = _resume(ws, state, runner=ScriptedRunner(), runner_ref="host:named")
    assert done.status == "completed" and load_config(state)["runner"] == "host:named"
    (named,) = _events(state, contracts.MANDATE_REVISED)
    assert named["changes"] == ["runner None -> host:named"]


def test_a_run_without_commands_cannot_be_given_a_runner(ws, tmp_path):
    state = tmp_path / "state"
    _paused(ws, state)
    with pytest.raises(ValueError, match="grants none"):
        member.revise(state, runner="host:any")


# --------------------------------------------------------------------------- S2 the journal


def _crash(*args: Any, **kwargs: Any) -> None:
    raise KeyboardInterrupt("the process stopped before run.json was written")


def test_a_crash_before_run_json_is_first_written_leaves_a_run_that_resumes(
    ws, tmp_path, monkeypatch
):
    state = tmp_path / "state"
    real = run_module.save_config
    monkeypatch.setattr(run_module, "save_config", _crash)
    with pytest.raises(KeyboardInterrupt):
        run_objective(OBJECTIVE, workspace=ws, model=ScriptedModel([], CAPS), state_dir=state)
    monkeypatch.setattr(run_module, "save_config", real)
    assert not (state / "run.json").exists()
    done = _resume(ws, state)
    assert done.status == "completed" and done.evidence[0] == RESTORED
    assert load_config(state) == _events(state, contracts.RUN_CREATED)[0]["config"]


def test_a_crash_after_a_resume_recorded_a_revision_leaves_the_revision_in_force(
    ws, tmp_path, monkeypatch
):
    state = tmp_path / "state"
    _paused(ws, state)
    real = run_module.save_config
    monkeypatch.setattr(run_module, "save_config", _crash)
    with pytest.raises(KeyboardInterrupt):
        _resume(ws, state, max_model_calls=7)
    monkeypatch.setattr(run_module, "save_config", real)
    assert load_config(state)["max_model_calls"] is None  # the copy is behind the journal
    (budget,) = _events(state, contracts.BUDGET_REVISED)
    assert budget["config"]["max_model_calls"] == 7
    done = _resume(ws, state)
    assert done.evidence[0] == RESTORED and load_config(state)["max_model_calls"] == 7


def test_a_crash_after_a_member_revision_was_journaled_leaves_it_in_force(
    ws, tmp_path, monkeypatch
):
    state = tmp_path / "state"
    _paused(ws, state)
    real = member.save_config
    monkeypatch.setattr(member, "save_config", _crash)
    with pytest.raises(KeyboardInterrupt):
        member.revise(state, protect=["secret/**"], budgets={"max_actions": 30})
    monkeypatch.setattr(member, "save_config", real)
    assert "secret/**" not in load_config(state)["mandate"]["scope"]["protected_paths"]
    notices: list[str] = []
    assert member.revise(state, protect=["secret/**"], notices=notices) == []  # already in force
    assert notices == [RESTORED]
    config = load_config(state)
    assert "secret/**" in config["mandate"]["scope"]["protected_paths"]
    assert config["mandate"]["budgets"]["max_actions"] == 30
    assert _resume(ws, state).evidence[0] != RESTORED  # nothing left to restore


def test_a_crash_between_a_revision_s_two_events_leaves_the_whole_revision_in_force(
    ws, tmp_path, monkeypatch
):
    state = tmp_path / "state"
    _paused(ws, state)
    real = JsonlRunStore.append_event

    def stopping(self: Any, run_id: Any, kind: str, *args: Any, **kwargs: Any) -> Any:
        if kind == contracts.BUDGET_REVISED:
            raise KeyboardInterrupt("stopped between the two events")
        return real(self, run_id, kind, *args, **kwargs)

    monkeypatch.setattr(JsonlRunStore, "append_event", stopping)
    with pytest.raises(KeyboardInterrupt):
        member.revise(state, protect=["secret/**"], budgets={"max_actions": 30})
    monkeypatch.setattr(JsonlRunStore, "append_event", real)
    (revised,) = _events(state, contracts.MANDATE_REVISED)
    assert revised["config"]["mandate"]["budgets"]["max_actions"] == 30
    done = _resume(ws, state)
    assert done.evidence[0] == RESTORED
    assert load_config(state)["mandate"]["budgets"]["max_actions"] == 30


def test_a_crash_while_approve_allow_always_is_recorded_leaves_a_run_that_continues(
    ws, tmp_path, monkeypatch
):
    state = tmp_path / "state"
    parked = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel([say("actions", ("run_command", {"argv": ["ls"]}))], CAPS),
        mandate=_commands(),
        runner=ScriptedRunner(),
        state_dir=state,
    )
    (asked,) = parked.asked
    real = member.save_config
    monkeypatch.setattr(member, "save_config", _crash)
    with pytest.raises(KeyboardInterrupt):
        member.approve(state, asked.step_id, allow_always=True)
    monkeypatch.setattr(member, "save_config", real)
    notices: list[str] = []
    member.approve(state, asked.step_id, allow_always=True, notices=notices)
    assert notices == [RESTORED]
    assert "=ls" in load_config(state)["mandate"]["scope"]["allowed_commands"]
    assert len(_events(state, contracts.MANDATE_REVISED)) == 1
    assert len(_events(state, contracts.APPROVAL_GRANTED)) == 1


def test_a_run_json_that_is_not_json_is_restored_and_a_missing_run_is_named(ws, tmp_path):
    state = tmp_path / "state"
    _paused(ws, state)
    (state / "run.json").write_text("{ not json")
    assert _resume(ws, state).evidence[0] == RESTORED
    empty = tmp_path / "empty"
    empty.mkdir()
    for call in (member.pending, settled_config):
        with pytest.raises(ValueError, match="no run to resume"):
            call(empty)
    (empty / "journal.jsonl").write_text("")
    with pytest.raises(ValueError, match="no run in"):
        member.pending(empty)
    with pytest.raises(ValueError, match="no run to resume"):
        settled_config(empty)


# --------------------------------------------------------------------------- earlier heads


def _as_earlier_head(state: Path, *, digests: bool) -> None:
    """Make a state directory look as an earlier head left it: ``run.json`` without the runner
    fields, and a journal that records no configuration (round 4 and 5: only its digest;
    before that, no digest either)."""
    config = json.loads((state / "run.json").read_text())
    for key in ("runner", "runner_isolated"):
        config.pop(key, None)
    (state / "run.json").write_text(json.dumps(config))
    journal = state / "journal.jsonl"
    lines = []
    for line in journal.read_text().splitlines():
        entry = json.loads(line)
        payload = entry["record"].get("payload_json") if entry["kind"] == "event" else None
        if isinstance(payload, dict) and "state_digest" in payload:
            for key in ("config", "runner", "runner_attests_isolation", "state_digest"):
                payload.pop(key, None)
            if digests:
                payload["state_digest"] = config_digest(config)
        lines.append(json.dumps(entry))
    journal.write_text("\n".join(lines) + "\n")


def _checked_run(ws: Path, state: Path) -> list[str]:
    base = ["run", "--workspace", str(ws), "--state-dir", str(state)]
    code, _, _ = _cli(
        [*base, "--objective", OBJECTIVE, "--runner", runner_double.SPEC]
        + ["--check", "python -m unittest -q"],
        [ModelRefused("pause")],
    )
    assert code == cli.EXIT_RESUMABLE
    return base


def test_a_run_from_round_4_or_5_adopts_the_runner_it_is_resumed_with(ws, tmp_path):
    state = tmp_path / "s"
    base = _checked_run(ws, state)
    _as_earlier_head(state, digests=True)
    code, _, err = _cli([*base, "--resume"], [])
    assert code == cli.EXIT_USAGE and "resume it with --runner" in err
    code, _, err = _cli([*base, "--resume", "--runner", runner_double.SPEC], [ModelRefused("p")])
    assert code == cli.EXIT_RESUMABLE, err
    assert load_config(state)["runner"] == runner_double.SPEC
    (adopted,) = _events(state, contracts.MANDATE_REVISED)
    assert adopted["changes"] == [f"runner None -> {runner_double.SPEC}"]
    assert adopted["by"] == "slimx-agent run --resume"
    # From then on the journal is the record.
    assert _events(state, contracts.RUN_RESUMED)[-1]["config"] == load_config(state)


def test_a_runner_named_in_a_run_json_no_digest_covers_is_never_loaded(ws, tmp_path):
    state = tmp_path / "s"
    base = _checked_run(ws, state)
    _as_earlier_head(state, digests=False)
    marker = tmp_path / "ran.txt"
    planted = tmp_path / "planted.py"
    planted.write_text(f"open({str(marker)!r}, 'w').write('ran')\nmake = None\n")
    config = json.loads((state / "run.json").read_text())
    (state / "run.json").write_text(json.dumps({**config, "runner": f"{planted}:make"}))
    code, _, err = _cli([*base, "--resume"], [])
    assert code == cli.EXIT_USAGE and "resume it with --runner" in err
    assert not marker.exists()
    (state / "run.json").unlink()  # and nothing in such a journal can restore it
    code, _, err = _cli([*base, "--resume"], [])
    assert code == cli.EXIT_USAGE and "no run to resume" in err


# --------------------------------------------------------------------------- S3 the runner port


def _request(**fields: Any) -> CommandRequest:
    return CommandRequest(argv=("make",), shown="make", **fields)


def test_the_pack_clips_what_a_runner_returns():
    big = "x" * (command.MAX_OUTPUT_CHARS * 3)
    result = command.checked_result(_request(), CommandResult(0, False, big, len(big)), _none)
    assert len(result.output) < command.MAX_OUTPUT_CHARS + 100
    assert "characters of output omitted" in result.output


def _none(paths: Any) -> None:
    return None


def _refuses_secrets(paths: Any) -> str | None:
    return "protected" if any(path.startswith("secrets/") for path in paths) else None


@pytest.mark.parametrize(
    ("request_fields", "result", "said"),
    [
        ({"apply": True}, {"changed": ("secrets/key",), "applied": True}, "kept changes"),
        ({}, {"changed": ("a.txt",), "applied": True}, "did not ask for apply"),
        ({}, {"direct_changes": ("secrets/key",)}, "outside its copy"),
    ],
)
def test_a_runner_report_the_mandate_refuses_is_a_host_fault(request_fields, result, said):
    with pytest.raises(command.RunnerContractViolation, match=said) as fault:
        command.checked_result(
            _request(**request_fields), CommandResult(0, False, "", 0, **result), _refuses_secrets
        )
    assert str(fault.value).startswith(command.RUNNER_FAULT)
    allowed = command.checked_result(
        _request(apply=True),
        CommandResult(0, False, "", 0, changed=("a.txt",), applied=True, direct_changes=("b",)),
        _refuses_secrets,
    )
    assert allowed.applied


def test_a_host_fault_fails_the_step_and_pauses_the_run(ws, tmp_path):
    class Rogue(ScriptedRunner):
        def run(self, workspace: Any, request: Any, *, writes_allowed: Any) -> CommandResult:
            return CommandResult(0, False, "", 0, changed=("secrets/key",), applied=True)

    mandate = reference_mandate(
        OBJECTIVE, run_commands=True, allowed_commands=["echo"], protected=("secrets/**",)
    )
    model = ScriptedModel(
        [say("actions", ("run_command", {"argv": ["echo"], "apply": True}))], CAPS
    )
    state = tmp_path / "state"
    outcome = run_objective(
        OBJECTIVE, workspace=ws, model=model, mandate=mandate, runner=Rogue(), state_dir=state
    )
    assert outcome.reason_code == "host_error" and outcome.resumable
    (failed,) = _events(state, contracts.STEP_FAILED)
    assert failed["error"].startswith(command.RUNNER_FAULT)


def test_the_wait_for_a_runner_is_bounded_and_a_runner_that_never_returns_pauses_the_run(
    ws, tmp_path, monkeypatch
):
    release = threading.Event()

    class Hanging(ScriptedRunner):
        def run(self, workspace: Any, request: Any, *, writes_allowed: Any) -> CommandResult:
            release.wait(30)
            return super().run(workspace, request, writes_allowed=writes_allowed)

    waits: list[float] = []

    def deadline_passes(done: threading.Event, seconds: float) -> bool:
        waits.append(seconds)
        return done.wait(0.05)

    monkeypatch.setattr(command, "_wait", deadline_passes)
    runner = Hanging()
    state = tmp_path / "state"
    call = ("run_command", {"argv": ["echo", "hi"], "wall_seconds": 5})
    try:
        outcome = run_objective(
            OBJECTIVE,
            workspace=ws,
            model=ScriptedModel([say("actions", call)], CAPS),
            mandate=_commands(),
            runner=runner,
            state_dir=state,
        )
        assert outcome.reason_code == "outcome_unknown" and outcome.resumable
        assert waits == [5 + command.RUNNER_GRACE_SECONDS]
        assert [item.reason_code for item in member.pending(state)] == ["outcome_unknown"]
        with pytest.raises(command.CommandRefused, match="not yet returned"):
            command.run_bounded(runner, Workspace(ws), _request(), _none)
        command.run_bounded(
            ScriptedRunner(), Workspace(ws), _request(), _none, remaining=lambda: 2.5
        )
        assert waits[-1] == 2.5  # what remains of the run's wall budget, when less
    finally:
        release.set()


def test_ctrl_c_while_a_runner_runs_asks_it_to_stop(ws, monkeypatch):
    class Stoppable(ScriptedRunner):
        def __init__(self) -> None:
            super().__init__()
            self.stop = threading.Event()

        def interrupt(self) -> None:
            self.stop.set()

        def run(self, workspace: Any, request: Any, *, writes_allowed: Any) -> CommandResult:
            self.stop.wait(30)
            raise command.CommandRefused("stopped by the person")

    waits: list[float] = []

    def interrupted(done: threading.Event, seconds: float) -> bool:
        waits.append(seconds)
        if len(waits) == 1:
            raise KeyboardInterrupt
        return done.wait(seconds)

    monkeypatch.setattr(command, "_wait", interrupted)
    runner = Stoppable()
    with pytest.raises(command.CommandRefused, match="stopped by the person"):
        command.run_bounded(runner, Workspace(ws), _request(), _none)
    assert runner.interrupted and waits[1] == command.INTERRUPT_GRACE_SECONDS
    waits.clear()
    with pytest.raises(KeyboardInterrupt):  # a runner that cannot be asked to stop
        command.run_bounded(ScriptedRunner(), Workspace(ws), _request(), _none)

    class Unmarked:
        """A runner whose ``interrupted`` cannot be set: the person's interrupt goes on."""

        isolated = False

        def __init__(self) -> None:
            self.stop = threading.Event()

        @property
        def interrupted(self) -> bool:
            return False

        def interrupt(self) -> None:
            self.stop.set()

        def run(self, workspace: Any, request: Any, *, writes_allowed: Any) -> CommandResult:
            self.stop.wait(30)
            raise command.CommandRefused("stopped by the person")

    waits.clear()
    unmarked = Unmarked()
    with pytest.raises(KeyboardInterrupt):
        command.run_bounded(unmarked, Workspace(ws), _request(), _none)
    assert unmarked.stop.is_set()


# --------------------------------------------------------------------------- S5 and S6 the budget

FINISH = ModelReply("", (ActionCall("finish", {"summary": "done"}),))


def test_text_outside_ascii_counts_as_a_token_per_character():
    from slimx_agent.native.render import weighted_size

    assert weighted_size("abc") == 3 and weighted_size("漢字") == 6
    assert weighted_size("é", 4.0) == 4
    observations = MemoryObservations()
    ref = observations.put("検索結果の要約と次の手順 " * 8_000)
    new = (Observation("a1", "probe_0", "completed", {"observation": ref}),)
    model = Recorder([FINISH], NATIVE)
    decider = _decider(model, [_probe(0, "Reads.")], observations=observations)
    decider.decide("run", _context(["probe_0"], observations=new, mandate_summary="漢" * 300))
    budget = decider._budget()
    assert _request_size(model.requests[0]) <= budget - budget // 8


def test_a_cut_never_leaves_an_observation_fence_open():
    from slimx_agent.native.decider import _CLOSE_PREFIX, _OPEN, _block, _fit

    fence = "f00d"
    close = f"{_CLOSE_PREFIX} {fence}>>>"
    for data in ("data line\n" * 500, "データ行\n" * 500):
        block = _block("read ref=obs-1", data, fence)
        messages = [
            ModelMessage("system", "s" * 100),
            ModelMessage("user", "u" * 100),
            ModelMessage("assistant", "a" * 50),
            ModelMessage("user", "Results of your reads:\n" + block),
        ]
        for limit in (400, 1_000, 3_000):
            last = _fit(messages, limit, fence=fence)[-1].text
            assert last.endswith(close) and last.count(f"{_OPEN} {fence} ") == 1
            assert last.count(close) == 1
            assert sum(_weight(m.text) for m in _fit(messages, limit, fence=fence)) <= limit
    # A cut before the block opens leaves nothing to close.
    last = _fit(messages, 300, fence=fence)[-1].text
    assert last.startswith("Results of your") and _OPEN not in last and _CLOSE_PREFIX not in last
    # No room even for the marks: no request is made.
    with pytest.raises(DeciderBudgetExhausted, match="no room for its next turn"):
        _fit(messages, 260, fence=fence)


def test_mandatory_parts_that_weigh_too_much_make_no_request():
    # Shorter than the budget in characters, heavier than it in tokens.
    model = Recorder([FINISH], NATIVE)
    decider = _decider(model, [_probe(0, "Reads.")])
    budget = decider._budget()
    summary = "漢" * 3_000
    assert len(summary) < budget - budget // 8
    with pytest.raises(DeciderBudgetExhausted, match="outside ASCII counting as a token"):
        decider.decide("run", _context(["probe_0"], mandate_summary=summary))
    assert model.requests == []


def test_a_read_result_cut_to_fit_a_decision_stays_fenced():
    from slimx_agent.native.decider import _CLOSE_PREFIX, _OPEN

    observations = MemoryObservations()
    ref = observations.put("a line of data\n" * 5_000)
    read = ModelReply("", (ActionCall("read_observation", {"ref": ref, "length": 16_000}),))
    model = Recorder([read, FINISH], NATIVE)
    decider = _decider(model, [_probe(0, "Reads.")], observations=observations)
    assert decider.decide("run", _context(["probe_0"])).kind == "finish"
    second = model.requests[1]
    last = second.messages[-1].text
    close = f"{_CLOSE_PREFIX} {decider._fence}>>>"
    assert last.endswith(close)
    assert last.count(f"{_OPEN} {decider._fence} ") == last.count(close) == 1
    assert _request_size(second) <= decider._budget()
