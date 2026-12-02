"""The strategy spends its budget on progress: a working set of files read, a finish the host
verifies without another model call, and a reason recorded with every action."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from runner_double import ScriptedRunner, unittest_check
from test_reference import CHECK, MODES, OBJECTIVE, ScriptedModel, _user, finish, say

from slimx_agent import contracts
from slimx_agent.mandate import Budgets
from slimx_agent.model import ActionCall, ModelReply
from slimx_agent.reference import JsonlRunStore, reference_mandate, run_objective


@pytest.fixture
def pkg(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.py").write_text("ALPHA = 1\n")
    (root / "b.py").write_text("BETA = 2\n")
    return root


def read(path: str) -> tuple[str, dict[str, Any]]:
    return ("read_file", {"path": path})


def test_files_read_stay_in_context_and_an_unchanged_re_read_says_so(pkg):
    seen: dict[str, str] = {}

    def third(request: Any) -> ModelReply:
        seen["third"] = _user(request)
        return say("actions", read("a.py"))

    def fourth(request: Any) -> ModelReply:
        seen["fourth"] = _user(request)
        return say("actions", ("edit_file", {"path": "a.py", "old_text": "1", "new_text": "3"}))

    def fifth(request: Any) -> ModelReply:
        seen["fifth"] = _user(request)
        return finish("actions")

    model = ScriptedModel(
        [say("actions", read("a.py")), say("actions", read("b.py")), third, fourth, fifth],
        MODES["actions"],
    )
    assert run_objective(OBJECTIVE, workspace=pkg, model=model).status == "completed"
    # Two decisions later, both files are still in context.
    assert "## Files you have read" in seen["third"]
    assert "ALPHA = 1" in seen["third"] and "BETA = 2" in seen["third"]
    # Re-reading an unchanged file is answered as such, not repeated.
    assert "unchanged since #1" in seen["fourth"] and seen["fourth"].count("ALPHA = 1") == 1
    # The run changed a.py: its stale content left the working set; b.py stayed.
    working = seen["fifth"].split("## Files you have read")[1].split("## New observations")[0]
    assert "ALPHA" not in working and "BETA = 2" in working


def test_a_resumed_run_keeps_only_the_files_the_host_shows_unchanged(pkg, tmp_path):
    # Files can change between drives (outside the run): a file read in an earlier drive is
    # shown as current only when the host's view of the workspace shows its content unchanged.
    from slimx_agent.model import ModelRefused

    state = tmp_path / "state"
    first = ScriptedModel(
        [say("actions", read("a.py"), read("b.py")), ModelRefused("pause")], MODES["actions"]
    )
    run_objective(OBJECTIVE, workspace=pkg, model=first, state_dir=state)
    (pkg / "b.py").write_text("BETA = 3\n")  # changed outside the run, between drives
    resumed = ScriptedModel([finish("actions")], MODES["actions"])
    run_objective(OBJECTIVE, workspace=pkg, model=resumed, state_dir=state, resume=True)
    working = _user(resumed.requests[0]).split("## Files you have read", 1)[1]
    assert "ALPHA = 1" in working and "BETA" not in working.split("## ", 1)[0]


def test_without_a_workspace_view_a_new_drive_shows_no_file_as_current(pkg, tmp_path):
    from slimx_agent.native import MemoryCheckpoints, MemoryObservations, NativeDecider
    from slimx_agent.objective import DecisionContext, Observation

    observations, checkpoints = MemoryObservations(), MemoryCheckpoints()
    requests: list[Any] = []

    class Model:
        capabilities = MODES["actions"]

        def complete(self, request: Any) -> ModelReply:
            requests.append(request)
            return finish("actions")

    def decider() -> NativeDecider[Any, Any]:
        from slimx_agent.actions import ActionCatalog
        from slimx_agent.contracts import GRANTABLE_TOOLS

        return NativeDecider(
            objective=OBJECTIVE,
            model=Model(),
            catalog=ActionCatalog(GRANTABLE_TOOLS, ()),
            sink=None,  # type: ignore[arg-type]
            checkpoints=checkpoints,
            observations=observations,
        )

    ref = observations.put("a.py (10 bytes, 1 lines)\n     1| ALPHA = 1")
    read_a = Observation("s1", "read_file", "completed", {"observation": ref})
    checkpoints.save(
        "r",
        {
            "version": 1,
            "mode": "actions",
            "proposed": {"s1": {"name": "read_file", "path": "a.py"}},
        },
    )
    decider().decide(
        "run", DecisionContext(run_id="r", iteration=1, mandate_digest="m", observations=(read_a,))
    )
    assert "ALPHA = 1" in _user(requests[-1]).split("## Files you have read", 1)[1]
    decider().decide(
        "run", DecisionContext(run_id="r", iteration=2, mandate_digest="m", first_of_drive=True)
    )
    assert "## Files you have read" not in _user(requests[-1])


def test_a_verified_deferred_finish_completes_without_another_model_call(pkg, tmp_path):
    (pkg / "test_ok.py").write_text(
        "import unittest\n\n\nclass T(unittest.TestCase):\n    def test(self):\n        pass\n"
    )
    state = tmp_path / "state"
    model = ScriptedModel([finish("actions", "nothing to change")], MODES["actions"])
    outcome = run_objective(
        OBJECTIVE,
        workspace=pkg,
        model=model,
        mandate=reference_mandate(
            OBJECTIVE, run_commands=True, check=CHECK, budgets=Budgets(max_decisions=1)
        ),
        runner=_runner(),
        check=CHECK,
        state_dir=state,
    )
    assert (outcome.status, outcome.verified, len(model.requests)) == ("completed", True, 1)


def test_a_drive_stopped_between_deferral_and_verdict_resumes_into_the_verdict(pkg, tmp_path):
    (pkg / "test_ok.py").write_text(
        "import unittest\n\n\nclass T(unittest.TestCase):\n    def test(self):\n        pass\n"
    )
    state = tmp_path / "state"
    tight = reference_mandate(
        OBJECTIVE, run_commands=True, check=CHECK, budgets=Budgets(max_actions=1)
    )
    model = ScriptedModel(
        [say("actions", read("a.py")), finish("actions", "done")], MODES["actions"]
    )
    paused = run_objective(
        OBJECTIVE,
        workspace=pkg,
        model=model,
        mandate=tight,
        runner=_runner(),
        check=CHECK,
        state_dir=state,
    )
    assert paused.reason_code == "budget_exhausted"  # the queued check could not run yet
    roomy = reference_mandate(
        OBJECTIVE, run_commands=True, check=CHECK, budgets=Budgets(max_actions=5)
    )
    resumed = ScriptedModel([], MODES["actions"])
    outcome = run_objective(
        OBJECTIVE,
        workspace=pkg,
        model=resumed,
        mandate=roomy,
        runner=_runner(),
        check=CHECK,
        state_dir=state,
        resume=True,
    )
    assert (outcome.status, outcome.verified, resumed.requests) == ("completed", True, [])
    assert outcome.summary == "" or outcome.summary == "done"


def test_a_rejected_verdict_reaches_the_next_prompt(pkg, tmp_path):
    (pkg / "test_bad.py").write_text(
        "import unittest\n\n\nclass T(unittest.TestCase):\n    def test(self):\n"
        "        self.fail('no')\n"
    )

    def after(request: Any) -> ModelReply:
        user = _user(request)
        assert "The host's verdict: the finish check failed on this workspace" in user
        assert "$ python -m unittest -q" in user
        return ModelReply("", (ActionCall("ask_member", {"question": "the test is wrong?"}),))

    model = ScriptedModel([finish("actions"), after], MODES["actions"])
    outcome = run_objective(
        OBJECTIVE,
        workspace=pkg,
        model=model,
        mandate=reference_mandate(OBJECTIVE, run_commands=True, check=CHECK),
        runner=_runner(),
        check=CHECK,
    )
    assert outcome.reason_code == "decider_blocked"


def test_the_working_set_is_bounded_and_follows_command_changes(pkg, tmp_path, monkeypatch):
    from slimx_agent.native import decider as decider_module

    monkeypatch.setattr(decider_module, "_MAX_FILES", 2)
    (pkg / "c.py").write_text("GAMMA = 3\n" + "# filler\n" * 3000)
    (pkg / "make_b.py").write_text(
        "import os\nopen('b.py', 'w').write('BETA = 9\\n')\nos.remove('c.py')\n"
    )
    seen: dict[str, str] = {}

    def look(request: Any) -> ModelReply:
        seen["after_reads"] = _user(request)
        return say("actions", ("run_command", {"argv": ["python", "make_b.py"], "apply": True}))

    def after_command(request: Any) -> ModelReply:
        seen["after_command"] = _user(request)
        return finish("actions")

    model = ScriptedModel(
        [
            say("actions", read("a.py")),
            say("actions", read("b.py")),
            say("actions", read("c.py")),
            look,
            after_command,
        ],
        __import__("slimx_agent.model", fromlist=["ModelCapabilities"]).ModelCapabilities(
            native_actions=True, context_tokens=4096
        ),
    )
    outcome = run_objective(
        OBJECTIVE,
        workspace=pkg,
        model=model,
        mandate=reference_mandate(OBJECTIVE, run_commands=True, allowed_commands=("python",)),
        runner=_runner(),
        state_dir=tmp_path / "state",
    )
    assert outcome.status == "completed"
    working = seen["after_reads"].split("## Files you have read")[1]
    assert "ALPHA" not in working  # evicted: at most two files are kept
    assert "Not shown (read again if needed): b.py" in working  # c.py filled the budget
    assert "b.py: changed by a command" in "\n".join(outcome.evidence)
    assert "c.py: deleted by a command" in "\n".join(outcome.evidence)
    later = seen["after_command"].split("## Files you have read")
    assert len(later) == 1 or "b.py" not in later[1].split("## New observations")[0]


def test_a_lost_observation_is_left_out_of_the_working_set(pkg, tmp_path):
    from slimx_agent.model import ModelRefused

    state = tmp_path / "state"
    run_objective(
        OBJECTIVE,
        workspace=pkg,
        model=ScriptedModel(
            [say("actions", read("a.py")), ModelRefused("pause")], MODES["actions"]
        ),
        state_dir=state,
    )
    for path in (state / "observations").iterdir():
        path.unlink()
    resumed = ScriptedModel([finish("actions")], MODES["actions"])
    run_objective(OBJECTIVE, workspace=pkg, model=resumed, state_dir=state, resume=True)
    assert "ALPHA = 1" not in _user(resumed.requests[0])


def test_an_action_with_its_own_reason_argument_keeps_it():
    from slimx_agent.actions import READ, ActionDescriptor, EffectLevel, Idempotency
    from slimx_agent.native.render import action_spec, takes_reason

    own = ActionDescriptor(
        name="log_reason",
        label="Log reason",
        family="x",
        capability=READ,
        level=EffectLevel.L0,
        idempotency=Idempotency.REPLAY_SAFE,
        arguments_schema={
            "type": "object",
            "properties": {"reason": {"type": "string"}},
            "additionalProperties": False,
        },
    )
    assert takes_reason(own) and action_spec(own).input_schema == own.arguments_schema


def test_every_action_carries_a_reason_that_never_reaches_the_handler(pkg, tmp_path):
    state = tmp_path / "state"

    def look(request: Any) -> ModelReply:
        spec = next(s for s in request.actions if s.name == "write_file")
        assert "reason" in spec.input_schema["properties"]
        assert "reason" in spec.input_schema["required"]
        return ModelReply(
            "",
            (
                ActionCall(
                    "write_file",
                    {"path": "c.py", "content": "GAMMA = 3\n", "reason": "add the constant"},
                ),
            ),
        )

    model = ScriptedModel([look, finish("actions")], MODES["actions"])
    assert run_objective(OBJECTIVE, workspace=pkg, model=model, state_dir=state).status == (
        "completed"
    )
    store = JsonlRunStore(state / "journal.jsonl")
    run_id = store.runs()[0].id
    (step,) = store.get_steps(run_id)
    assert step.arguments == {"path": "c.py", "content": "GAMMA = 3\n"}
    made = [e["payload_json"] for e in store.events(run_id) if e["type"] == contracts.DECISION_MADE]
    assert made[0]["rationale"] == "write_file: add the constant"


def _runner() -> ScriptedRunner:
    """A runner double: the finish check passes unless a test calls self.fail, and
    ``python make_b.py`` rewrites b.py and deletes c.py (no process runs)."""
    return ScriptedRunner(
        {
            "python -m unittest -q": unittest_check,
            "python make_b.py": {"files": {"b.py": "BETA = 9\n", "c.py": None}},
        }
    )
