"""Review round 7: a runner's result of the wrong shape is a host fault, never an unknown outcome
or a partial check; and the runner a resume runs is the one the person names, never one a
journal line alone can choose."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import runner_double
from runner_double import ScriptedRunner
from test_reference import MODES, OBJECTIVE, ScriptedModel, _cli, finish, say

from slimx_agent import contracts
from slimx_agent.capabilities import command
from slimx_agent.capabilities.command import CommandRequest, CommandResult
from slimx_agent.model import ModelRefused
from slimx_agent.reference import JsonlRunStore, cli, reference_mandate, run_objective
from slimx_agent.reference.run import load_config
from slimx_agent.reference.state import config_record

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


# --------------------------------------------------------------------------- T1 result shape

APPLY = CommandRequest(argv=("make",), shown="make", apply=True)


def _refuses_tests(paths: Any) -> str | None:
    return "protected" if any(path.startswith("tests/") for path in paths) else None


def _result(**fields: Any) -> CommandResult:
    base: dict[str, Any] = {"exit_code": 0, "timed_out": False, "output": "", "output_bytes": 0}
    return CommandResult(**{**base, **fields})


WRONG_SHAPES: dict[str, Any] = {
    "a dict, not a CommandResult": {"exit_code": 0, "output": ""},
    "None": None,
    "output None": _result(output=None),
    "output bytes": _result(output=b"done"),
    "not_applied None": _result(not_applied=None),
    "exit_code text": _result(exit_code="0"),
    "exit_code a bool": _result(exit_code=True),
    "exit_code a float": _result(exit_code=1.5),
    "output_bytes a bool": _result(output_bytes=True),
    "output_bytes text": _result(output_bytes="4"),
    "timed_out an int": _result(timed_out=0),
    "applied text": _result(applied="yes"),
    "output_overflow None": _result(output_overflow=None),
    "changes_listed an int": _result(changes_listed=1),
    # A string for a list: each character would be checked as a path, so the protected path
    # inside it would pass.
    "changed a string": _result(changed="tests/x.py", applied=True),
    "deleted a string": _result(deleted="tests/x.py", applied=True),
    "direct_changes a string": _result(direct_changes="tests/x.py"),
    "changed holds numbers": _result(changed=[1, 2], applied=True),
    "changed holds None": _result(changed=("a.txt", None), applied=True),
    "changed a set": _result(changed={"a.txt"}, applied=True),
}


@pytest.mark.parametrize("label", sorted(WRONG_SHAPES))
def test_a_result_of_the_wrong_shape_is_a_host_fault(label):
    with pytest.raises(command.RunnerContractViolation, match="malformed result") as fault:
        command.checked_result(APPLY, WRONG_SHAPES[label], _refuses_tests)
    assert str(fault.value).startswith(command.RUNNER_FAULT)


def test_a_result_of_the_right_shape_is_checked_and_its_lists_become_tuples():
    result = command.checked_result(
        APPLY, _result(changed=["src/a.py"], deleted=[], applied=True), _refuses_tests
    )
    assert result.changed == ("src/a.py",) and result.deleted == ()
    with pytest.raises(command.RunnerContractViolation, match="tests/x.py"):
        command.checked_result(APPLY, _result(changed=["tests/x.py"], applied=True), _refuses_tests)


@pytest.mark.parametrize(
    "returned",
    [
        {"exit_code": 0, "output": "done"},
        _result(changed="tests/x.py", applied=True),
    ],
    ids=["a dict", "a string for the change list"],
)
def test_a_malformed_result_pauses_the_run_as_a_host_fault(ws, tmp_path, returned):
    class Malformed(ScriptedRunner):
        def run(self, workspace: Any, request: Any, *, writes_allowed: Any) -> Any:
            return returned

    mandate = reference_mandate(
        OBJECTIVE, run_commands=True, allowed_commands=["make"], protected=("tests/**",)
    )
    call = ("run_command", {"argv": ["make"], "apply": True})
    state = tmp_path / "state"
    outcome = run_objective(
        OBJECTIVE,
        workspace=ws,
        model=ScriptedModel([say("actions", call), finish("actions")], CAPS),
        mandate=mandate,
        runner=Malformed(),
        state_dir=state,
    )
    assert outcome.reason_code == "host_error" and outcome.resumable
    (failed,) = _events(state, contracts.STEP_FAILED)
    assert failed["error"].startswith(command.RUNNER_FAULT) and "malformed" in failed["error"]


# --------------------------------------------------------------------------- T2 the named runner


def _started(ws: Path, state: Path) -> list[str]:
    base = ["run", "--workspace", str(ws), "--state-dir", str(state)]
    code, _, _ = _cli(
        [*base, "--objective", OBJECTIVE, "--runner", runner_double.SPEC]
        + ["--allow-command", "echo"],
        [ModelRefused("pause")],
    )
    assert code == cli.EXIT_RESUMABLE
    return base


def test_a_forged_journal_line_cannot_choose_the_runner_a_resume_runs(ws, tmp_path):
    marker = tmp_path / "forged-ran.txt"
    forged_runner = tmp_path / "forged_runner.py"
    forged_runner.write_text(
        f"open({str(marker)!r}, 'w').write('ran')\n"
        "import runner_double\nmake = runner_double.make_runner\n"
    )
    state = tmp_path / "s"
    base = _started(ws, state)
    # One appended line, as a process running as the person could write it: another runner
    # and no protected paths.
    config = load_config(state)
    scope = {**config["mandate"]["scope"], "protected_paths": []}
    forged = {**config, "runner": f"{forged_runner}:make", "mandate": {**config["mandate"]}}
    forged["mandate"]["scope"] = scope
    store = JsonlRunStore(state / "journal.jsonl")
    store.append_event(
        store.runs()[0].id,
        contracts.MANDATE_REVISED,
        payload={"changes": ["forged"], **config_record(forged)},
    )
    code, _, err = _cli([*base, "--resume", "--runner", runner_double.SPEC], [])
    assert code == cli.EXIT_USAGE
    assert "the stored reference and the one given differ" in err
    assert f"{forged_runner}:make" in err and runner_double.SPEC in err
    assert "revise --runner" in err
    # The reference printed is the run's record, not a fact: the refusal says to check it.
    assert "the run's record names" in err and "check it" in err
    code, _, err = _cli([*base, "--resume"], [])
    assert code == cli.EXIT_USAGE and "name it with --runner" in err
    assert f"{forged_runner}:make" in err
    assert "the run's record names" in err and "check it before you name it" in err
    assert not marker.exists()  # the forged runner never ran


def test_the_runner_named_again_is_compared_by_identity_not_spelling(ws, tmp_path):
    state = tmp_path / "s"
    base = _started(ws, state)
    # The stored reference is a path; the same file named as a module is the same runner.
    code, _, err = _cli(
        [*base, "--resume", "--runner", "runner_double:make_runner"], [finish("actions")]
    )
    assert code == cli.EXIT_COMPLETED, err
    assert load_config(state)["runner"] == runner_double.SPEC  # the run keeps its reference


def test_a_stored_runner_that_cannot_be_found_matches_nothing(ws, tmp_path):
    state = tmp_path / "s"
    base = _started(ws, state)
    code, _, _ = _cli(["revise", "--state-dir", str(state), "--runner", "no_such_runner_mod:make"])
    assert code == cli.EXIT_COMPLETED
    code, _, err = _cli([*base, "--resume", "--runner", runner_double.SPEC], [])
    assert code == cli.EXIT_USAGE and "the stored reference and the one given differ" in err


def test_runner_origins(tmp_path):
    assert cli.runner_origin("builtins:make") != cli.runner_origin("sys:make")
    gone = cli.runner_origin(f"{tmp_path / 'gone.py'}:make")
    assert gone[1][0][0] == "missing"
    assert cli.runner_origin(runner_double.SPEC) == cli.runner_origin("runner_double:make_runner")
    assert cli.runner_origin(runner_double.SPEC) != cli.runner_origin(runner_double.ISOLATED_SPEC)
