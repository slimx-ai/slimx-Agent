"""The reference host end to end: a scripted model drives real packs in a temporary workspace."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import example_runner
import pytest
import runner_double

import slimx_agent
from slimx_agent import contracts, engine
from slimx_agent.capabilities.notes import Note
from slimx_agent.capabilities.workspace import Workspace
from slimx_agent.mandate import Budgets, describe_mandate
from slimx_agent.model import (
    ActionCall,
    ModelCapabilities,
    ModelRefused,
    ModelReply,
    ModelRequest,
)
from slimx_agent.native import StrategySettings
from slimx_agent.objective import ACT, Decision, Proposal
from slimx_agent.reference import (
    GuidanceInbox,
    InMemoryRunStore,
    JsonlRunStore,
    ReferenceHost,
    StoreSink,
    cli,
    reference_mandate,
    run_objective,
)
from slimx_agent.reference.host import workspace_digest
from slimx_agent.reference.run import RunOutcome, load_config
from slimx_agent.reference.state import (
    FileCheckpoints,
    FileObservations,
    JsonlNotebook,
    RecordingModel,
    read_lines,
)
from slimx_agent.tools import ToolRegistry

MODES = {
    "actions": ModelCapabilities(native_actions=True, json_mode=True, context_tokens=16_000),
    "json": ModelCapabilities(json_mode=True, context_tokens=16_000),
    "fenced": ModelCapabilities(context_tokens=16_000),
}
CHECK = ["python", "-m", "unittest", "-q"]
OBJECTIVE = "Make the greeting test pass."


class ScriptedModel:
    """Answers each request with the next scripted item: a reply, an exception, or a function of
    the request returning a reply."""

    def __init__(self, replies: list[Any], capabilities: ModelCapabilities) -> None:
        self.replies = list(replies)
        self.requests: list[ModelRequest] = []
        self._capabilities = capabilities

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    def complete(self, request: ModelRequest) -> ModelReply:
        self.requests.append(request)
        if not self.replies:
            raise AssertionError("the script ran out")
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item(request) if callable(item) else item


def say(mode: str, *calls: tuple[str, dict[str, Any]], rationale: str = "next step") -> ModelReply:
    """One reply in the given output format."""
    if mode == "actions":
        return ModelReply(rationale, tuple(ActionCall(name, args) for name, args in calls))
    body: dict[str, Any] = {"rationale": rationale}
    actions = []
    for name, args in calls:
        if name == "finish":
            body["finish"] = args["summary"]
        elif name == "ask_member":
            body["ask"] = args["question"]
        else:
            actions.append({"name": name, "arguments": args})
    if actions:
        body["actions"] = actions
    text = json.dumps(body)
    return ModelReply(text if mode == "json" else f"Plan.\n```json\n{text}\n```")


def finish(mode: str, summary: str = "fixed") -> ModelReply:
    return say(mode, ("finish", {"summary": summary}))


def _user(request: ModelRequest) -> str:
    return request.messages[1].text


def _system(request: ModelRequest) -> str:
    return request.messages[0].text


@pytest.fixture
def greet(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "greet.py").write_text('def greet(name):\n    return "Hello " + name\n')
    (root / "test_greet.py").write_text(
        "import unittest\n\nfrom greet import greet\n\n\n"
        "class GreetTest(unittest.TestCase):\n"
        "    def test_greet(self):\n"
        '        self.assertEqual(greet("Ada"), "Hello, Ada!")\n'
    )
    return root


def _runner() -> Any:
    """The example host runner (real processes): for the end-to-end runs only."""
    return example_runner.runner(max_wall_seconds=60)


# --------------------------------------------------------------------------- the repair journey


@pytest.mark.parametrize("mode", sorted(MODES))
def test_a_multi_step_repair_is_verified_on_every_output_path(mode, greet, tmp_path):
    def diagnose(request: ModelRequest) -> ModelReply:
        user = _user(request)
        # The failing finish check reached the decider as an observation, with the hint.
        assert "$ python -m unittest -q" in user and "FAILED" in user
        assert "Your last finish was not accepted" in user
        return say(
            mode,
            (
                "edit_file",
                {
                    "path": "greet.py",
                    "old_text": '"Hello " + name + "!"',
                    "new_text": '"Hello, " + name + "!"',
                },
            ),
            rationale="the comma is missing",
        )

    model = ScriptedModel(
        [
            say(mode, ("read_file", {"path": "greet.py"})),
            say(mode, ("read_file", {"path": "test_greet.py"})),
            say(mode, ("run_command", {"argv": CHECK})),
            say(
                mode,
                (
                    "edit_file",
                    {
                        "path": "greet.py",
                        "old_text": '"Hello " + name',
                        "new_text": '"Hello " + name + "!"',
                    },
                ),
            ),
            finish(mode, "added the exclamation mark"),
            diagnose,
            # Deferred; the check passes on the unchanged tree and the host's verdict completes
            # the run without asking the model to finish again.
            finish(mode, "greeting fixed and the check passes"),
        ],
        MODES[mode],
    )
    outcome = run_objective(
        OBJECTIVE,
        workspace=greet,
        model=model,
        mandate=reference_mandate(
            OBJECTIVE, run_commands=True, allowed_commands=("python -m unittest",), check=CHECK
        ),
        runner=_runner(),
        check=CHECK,
        state_dir=tmp_path / "state",
    )
    assert outcome.status == "completed", outcome
    assert outcome.verified and outcome.summary == "greeting fixed and the check passes"
    assert (
        greet / "greet.py"
    ).read_text() == 'def greet(name):\n    return "Hello, " + name + "!"\n'
    assert not model.replies
    # Every observation reached the model: the file it read, then the failing run.
    assert 'return "Hello " + name' in _user(model.requests[1])
    assert "FAILED (failures=1)" in _user(model.requests[3])
    store = JsonlRunStore(tmp_path / "state" / "journal.jsonl")
    steps = store.get_steps(outcome.run_id)
    assert [s.origin for s in steps].count("check") == 2
    assert [s.status for s in steps] == ["completed"] * len(steps)
    made = [
        e["payload_json"]
        for e in store.events(outcome.run_id)
        if e["type"] == contracts.DECISION_MADE
    ]
    decided = [m for m in made if m["kind"] == "finish" and not m.get("reverified")]
    reverified = [m for m in made if m.get("reverified")]
    assert [m.get("deferred", False) for m in decided] == [True, True]
    assert [m["accepted"] for m in reverified] == [False, True]
    assert "failed on this workspace" in reverified[0]["verdict"]
    assert outcome.decisions == 7 and outcome.actions == 7


def test_malformed_output_gets_one_repair_turn_then_the_run_continues(greet, tmp_path):
    model = ScriptedModel(
        [
            ModelReply("I would read the file first, I think."),
            say("json", ("read_file", {"path": "greet.py"})),
            finish("json"),
        ],
        MODES["json"],
    )
    state = tmp_path / "state"
    outcome = run_objective(OBJECTIVE, workspace=greet, model=model, state_dir=state)
    assert outcome.status == "completed" and not outcome.verified
    usage = json.loads((state / "usage.json").read_text())
    assert outcome.decisions == 2 and usage["calls"] == 3
    assert usage["purposes"] == {"decide": 2, "repair": 1}
    assert [r.purpose for r in model.requests] == ["decide", "repair", "decide"]
    assert "could not be used" in model.requests[1].messages[-1].text


def test_an_oversized_observation_is_excerpted_and_read_back_by_reference(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    lines = [f"filler line {n} " + "x" * 70 for n in range(1, 1501)]
    lines[700] = "NEEDLE: the setting is 42"
    (root / "big.txt").write_text("\n".join(lines))

    def read_back(request: ModelRequest) -> ModelReply:
        user = _user(request)
        assert "NEEDLE" not in user and "use read_observation for more" in user
        ref = user.split("ref=", 1)[1].split()[0].rstrip(">")
        return say("actions", ("read_observation", {"ref": ref, "pattern": "NEEDLE"}))

    def conclude(request: ModelRequest) -> ModelReply:
        assert "701| NEEDLE: the setting is 42" in request.messages[-1].text
        return finish("actions", "the setting is 42")

    model = ScriptedModel(
        [say("actions", ("read_file", {"path": "big.txt"})), read_back, conclude],
        MODES["actions"],
    )
    outcome = run_objective("Find the setting.", workspace=root, model=model)
    assert outcome.status == "completed" and outcome.summary == "the setting is 42"


def test_commands_are_not_offered_without_a_runner(greet):
    def check_offer(request: ModelRequest) -> ModelReply:
        assert "run_command" not in [spec.name for spec in request.actions]
        return say("actions", ("run_command", {"argv": CHECK}))

    model = ScriptedModel(
        [
            check_offer,
            say("actions", ("ask_member", {"question": "May I run the tests?"})),
        ],
        MODES["actions"],
    )
    outcome = run_objective(OBJECTIVE, workspace=greet, model=model)
    assert outcome.status == "paused" and outcome.reason_code == "decider_blocked"
    assert outcome.detail == "May I run the tests?" and outcome.resumable
    assert "'run_command' is not an available action" in model.requests[1].messages[-1].text
    with pytest.raises(ValueError, match="needs a command runner"):
        run_objective(OBJECTIVE, workspace=greet, model=model, check=CHECK)


def test_a_proposed_command_without_the_grant_is_refused_by_policy(greet):
    """The native strategy never proposes an unavailable action; a host-supplied decider that
    does meets the policy: the missing grant refuses it."""
    store = InMemoryRunStore()
    run = store.create_run(allowed_tools_json=["code_write"])
    mandate = reference_mandate(OBJECTIVE)  # no commands: no code_write grant
    host = ReferenceHost(
        store, mandate, FileObservations(greet.parent / "obs"), workspace=Workspace(greet)
    )

    class Proposer:
        def __init__(self) -> None:
            self.contexts: list[Any] = []

        def decide(self, run_: Any, context: Any) -> Decision[Any]:
            self.contexts.append(context)
            if len(self.contexts) == 1:
                steps = StoreSink(store).propose(
                    run_, "d1", [Proposal("run_command", {"argv": CHECK})]
                )
                return Decision(ACT, "d1", tuple(steps))
            return Decision("blocked", "d2", reason="stop")

    from slimx_agent.capabilities import command as command_pack

    registry: ToolRegistry[Any, Any, Any, Any] = ToolRegistry()
    pack = command_pack.pack(
        Workspace(greet),
        runner_double.ScriptedRunner(),
        lambda r: mandate,
        FileObservations(greet.parent / "obs"),
    )
    pack.register(registry)
    decider = Proposer()
    engine.execute_run(
        store,
        registry,
        run,
        profile=None,
        decider=decider,
        host=host,
        catalog=contracts.BUILTIN_ACTIONS,
    )
    (step,) = store.get_steps(run.id)
    assert step.status == "skipped"
    observation = decider.contexts[1].observations[0]
    assert observation.reason_code == "grant_missing"
    withheld = dict(decider.contexts[0].unavailable_actions)
    assert "was not enabled for this run" in withheld["run_command"]


# --------------------------------------------------------------------------- mandate stops


def test_a_write_outside_the_scope_waits_for_a_member_and_a_wider_mandate_admits_it(
    greet, tmp_path
):
    state = tmp_path / "state"
    narrow = reference_mandate(OBJECTIVE, scope=("src/**",))
    model = ScriptedModel(
        [say("actions", ("write_file", {"path": "NOTES.md", "content": "hi"}))], MODES["actions"]
    )
    outcome = run_objective(
        OBJECTIVE, workspace=greet, model=model, mandate=narrow, state_dir=state
    )
    assert outcome.status == "awaiting_approval" and outcome.resumable
    (asked,) = outcome.asked
    assert (asked.type, asked.reason_code) == ("write_file", "out_of_scope")
    assert "NOTES.md" in asked.arguments and not (greet / "NOTES.md").exists()
    # A member widens the mandate; the parked action is evaluated again and admitted.
    wide = reference_mandate(OBJECTIVE)
    resumed = ScriptedModel([finish("actions", "noted")], MODES["actions"])
    final = run_objective(
        OBJECTIVE, workspace=greet, model=resumed, mandate=wide, state_dir=state, resume=True
    )
    assert final.status == "completed" and (greet / "NOTES.md").read_text() == "hi"
    assert load_config(state)["mandate"]["scope"]["file_globs"] == ["**"]


def test_protected_paths_and_paths_outside_the_workspace_never_change(greet, tmp_path):
    (greet / ".git").mkdir()
    (greet / ".git" / "config").write_text("[core]\n")
    model = ScriptedModel(
        [
            say("actions", ("write_file", {"path": "../escape.txt", "content": "x"})),
            say("actions", ("write_file", {"path": ".git/config", "content": "evil"})),
        ],
        MODES["actions"],
    )
    outcome = run_objective(OBJECTIVE, workspace=greet, model=model)
    assert outcome.status == "awaiting_approval"
    assert [(a.type, a.reason_code) for a in outcome.asked] == [("write_file", "protected_path")]
    assert (greet / ".git" / "config").read_text() == "[core]\n"
    assert not (tmp_path / "escape.txt").exists()
    # The path outside was refused by policy before any handler ran, and the model saw why.
    assert "[invalid_arguments]" in _user(model.requests[1])


def test_guidance_mid_run_supersedes_the_pending_action_and_changes_course(greet):
    class Inbox(GuidanceInbox):
        def pending(self):
            if (greet / "a.txt").exists() and not self.posted:
                self.posted = True
                self.post("Do not write b.txt; write c.txt instead.")
            return super().pending()

    inbox = Inbox()
    inbox.posted = False

    def follow(request: ModelRequest) -> ModelReply:
        assert "Do not write b.txt; write c.txt instead." in _system(request)
        assert "superseded_by_guidance" in _user(request)
        return say("actions", ("write_file", {"path": "c.txt", "content": "c"}))

    model = ScriptedModel(
        [
            say(
                "actions",
                ("write_file", {"path": "a.txt", "content": "a"}),
                ("write_file", {"path": "b.txt", "content": "b"}),
            ),
            follow,
            finish("actions"),
        ],
        MODES["actions"],
    )
    outcome = run_objective(OBJECTIVE, workspace=greet, model=model, guidance=inbox)
    assert outcome.status == "completed"
    assert (greet / "a.txt").exists() and (greet / "c.txt").exists()
    assert not (greet / "b.txt").exists()
    assert inbox.pending() == []


def test_budget_exhaustion_pauses_cleanly_and_a_larger_budget_resumes(greet, tmp_path):
    state = tmp_path / "state"
    tight = reference_mandate(OBJECTIVE, budgets=Budgets(max_actions=1))
    model = ScriptedModel(
        [
            say("actions", ("read_file", {"path": "greet.py"})),
            say("actions", ("read_file", {"path": "test_greet.py"})),
        ],
        MODES["actions"],
    )
    outcome = run_objective(OBJECTIVE, workspace=greet, model=model, mandate=tight, state_dir=state)
    assert (outcome.status, outcome.reason_code) == ("paused", "budget_exhausted")
    assert outcome.resumable and outcome.actions == 1
    roomy = reference_mandate(OBJECTIVE, budgets=Budgets(max_actions=10))
    resumed = ScriptedModel([finish("actions", "read both")], MODES["actions"])
    final = run_objective(
        OBJECTIVE, workspace=greet, model=resumed, mandate=roomy, state_dir=state, resume=True
    )
    assert final.status == "completed" and final.actions == 2
    # The pending read ran first; the strategy's log came back from its checkpoint.
    assert "#1 read_file" in _user(resumed.requests[0]) and "#2 read_file" in _user(
        resumed.requests[0]
    )


def test_identical_re_reads_are_no_progress_and_stop_the_run(greet):
    """Every read stores a fresh observation reference; the stall rule must look past it."""
    model = ScriptedModel(
        [say("actions", ("read_file", {"path": "greet.py"})) for _ in range(12)],
        MODES["actions"],
    )
    outcome = run_objective(OBJECTIVE, workspace=greet, model=model)
    assert (outcome.status, outcome.reason_code) == ("paused", "repeated_action")
    # One more model call than before: the reflection turn, whose repeat is not run either.
    assert outcome.actions <= 3 and len(model.replies) >= 8


def test_re_reading_a_file_that_changed_is_progress(greet):
    def changed(version: int) -> Callable[[ModelRequest], ModelReply]:
        def reply(request: ModelRequest) -> ModelReply:
            (greet / "greet.py").write_text(f"# version {version}\n")
            return say("actions", ("read_file", {"path": "greet.py"}))

        return reply

    model = ScriptedModel(
        [changed(1), changed(2), changed(3), changed(4), finish("actions")], MODES["actions"]
    )
    outcome = run_objective(OBJECTIVE, workspace=greet, model=model)
    assert outcome.status == "completed" and outcome.actions == 4


def test_a_model_port_refusal_pauses_with_resumable_state(greet, tmp_path):
    model = ScriptedModel(
        [
            say("actions", ("read_file", {"path": "greet.py"})),
            ModelRefused("call cap of 1 reached"),
        ],
        MODES["actions"],
    )
    outcome = run_objective(OBJECTIVE, workspace=greet, model=model, state_dir=tmp_path / "s")
    assert (outcome.status, outcome.reason_code) == ("paused", "decider_blocked")
    assert "call cap of 1 reached" in outcome.detail and outcome.resumable


# --------------------------------------------------------------------------- a fresh process

CHILD = r"""
import json, sys
from slimx_agent.model import ActionCall, ModelCapabilities, ModelReply
from slimx_agent.reference import run_objective

spec = json.loads(open(sys.argv[1]).read())

class Model:
    capabilities = ModelCapabilities(native_actions=True, json_mode=True, context_tokens=16000)
    def __init__(self):
        self.replies = list(spec["replies"])
    def complete(self, request):
        if "first" not in spec:
            spec["first"] = request.messages[1].text
            open(spec["first_path"], "w").write(spec["first"])
        name, args = self.replies.pop(0)
        return ModelReply("go", (ActionCall(name, args),))

outcome = run_objective(spec["objective"], workspace=spec["workspace"], model=Model(),
                        state_dir=spec["state"], resume=True)
print(json.dumps(outcome.to_json()))
"""


def test_a_fresh_process_resumes_from_the_journal_and_the_checkpoint(greet, tmp_path):
    state = tmp_path / "state"
    model = ScriptedModel(
        [say("actions", ("read_file", {"path": "greet.py"})), ModelRefused("stop here")],
        MODES["actions"],
    )
    first = run_objective(OBJECTIVE, workspace=greet, model=model, state_dir=state)
    assert first.reason_code == "decider_blocked"
    script, spec_path = tmp_path / "child.py", tmp_path / "spec.json"
    script.write_text(CHILD)
    spec_path.write_text(
        json.dumps(
            {
                "objective": OBJECTIVE,
                "workspace": str(greet),
                "state": str(state),
                "first_path": str(tmp_path / "first.txt"),
                "replies": [
                    [
                        "write_file",
                        {
                            "path": "greet.py",
                            "content": 'def greet(name):\n    return f"Hello, {name}!"\n',
                        },
                    ],
                    ["finish", {"summary": "rewrote greet"}],
                ],
            }
        )
    )
    package_root = Path(slimx_agent.__file__).resolve().parents[1]
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(package_root),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    done = subprocess.run(
        [sys.executable, str(script), str(spec_path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    outcome = json.loads(done.stdout)
    assert outcome["status"] == "completed" and outcome["run_id"] == first.run_id
    # read, then (in the new process) write; decisions: act, blocked, act, finish.
    assert outcome["actions"] == 2 and outcome["decisions"] == 4
    # The new process's first prompt carried the log restored from the checkpoint.
    first_prompt = (tmp_path / "first.txt").read_text()
    assert "#1 read_file" in first_prompt
    assert 'f"Hello, {name}!"' in (greet / "greet.py").read_text()


# --------------------------------------------------------------------------- what is stored


def test_the_state_directory_keeps_no_prompt_unless_asked(greet, tmp_path):
    (greet / "secret_doc.txt").write_text("MARKER-IN-FILE")
    state = tmp_path / "state"

    def script() -> list[Any]:
        return [say("actions", ("read_file", {"path": "secret_doc.txt"})), finish("actions")]

    run_objective(
        OBJECTIVE, workspace=greet, model=ScriptedModel(script(), MODES["actions"]), state_dir=state
    )
    for name in ("journal.jsonl", "run.json"):
        assert "MARKER-IN-FILE" not in (state / name).read_text()
    checkpoints = list(state.glob("checkpoint-*.json"))
    assert checkpoints and "MARKER-IN-FILE" not in checkpoints[0].read_text()
    assert not (state / "prompts.jsonl").exists()
    # The observation itself is kept (redacted) so a resumed run can read it again.
    assert any("MARKER-IN-FILE" in p.read_text() for p in (state / "observations").iterdir())
    recorded = tmp_path / "recorded"
    run_objective(
        OBJECTIVE,
        workspace=greet,
        model=ScriptedModel(script(), MODES["actions"]),
        state_dir=recorded,
        record_prompts=True,
    )
    prompts = read_lines(recorded / "prompts.jsonl")
    assert len(prompts) == 2 and "MARKER-IN-FILE" in json.dumps(prompts)
    assert prompts[0]["reply"]["calls"][0]["name"] == "read_file"


def test_a_written_files_content_stays_out_of_the_checkpoint(greet, tmp_path):
    state = tmp_path / "state"
    model = ScriptedModel(
        [
            say("actions", ("write_file", {"path": "big.txt", "content": "PAYLOAD-" + "x" * 5000})),
            finish("actions"),
        ],
        MODES["actions"],
    )
    run_objective(OBJECTIVE, workspace=greet, model=model, state_dir=state)
    (checkpoint,) = state.glob("checkpoint-*.json")
    assert "x" * 300 not in checkpoint.read_text()


def test_the_journal_replays_and_tolerates_only_a_cut_short_last_line(tmp_path):
    path = tmp_path / "journal.jsonl"
    store = JsonlRunStore(path)
    run = store.create_run("r1")
    step = store.add_step("r1", "read_file", {"path": "a"}, title="Read a")
    store.set_step_state(step.id, "completed", output_refs={"observation": "obs-1"}, error=None)
    store.append_event("r1", contracts.STEP_COMPLETED, step_id=step.id, payload={"n": 1})
    store.set_run_status(run, "paused")
    with path.open("a") as handle:
        handle.write('\n{"kind": "event", "rec')
    again = JsonlRunStore(path)
    assert again.get_run("r1").status == "paused"
    assert again.get_step(step.id).output_refs == {"observation": "obs-1"}
    assert again.drained_events("r1", 0)[0]["payload_json"] == {"n": 1}
    assert again.next_sequence("r1") == 2
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], "not json", *lines[1:]]) + "\n")
    with pytest.raises(ValueError, match="line 2 is not a journal entry"):
        JsonlRunStore(path)
    path.write_text(json.dumps({"kind": "mystery", "record": {}}) + "\n" + lines[0] + "\n")
    with pytest.raises(ValueError, match="line 1"):
        JsonlRunStore(path)


def test_a_torn_last_record_is_cut_away_before_the_next_append(tmp_path):
    path = tmp_path / "journal.jsonl"
    JsonlRunStore(path).create_run("r1")
    with path.open("a") as handle:
        handle.write('{"kind": "event", "rec')  # a crash mid-write
    reopened = JsonlRunStore(path)
    reopened.add_step("r1", "read_file", {"path": "a"})
    third = JsonlRunStore(path)
    assert [step.type for step in third.get_steps("r1")] == ["read_file"]
    assert path.read_text().endswith("\n")
    # A whole record that only lost its newline is kept, and its newline restored.
    path.write_text(path.read_text() + "\n" + json.dumps({"kind": "run", "record": {"id": "r2"}}))
    assert JsonlRunStore(path).get_run("r2") is not None and path.read_text().endswith("}\n")
    # A complete final line that does not parse is not a torn record: refused, and a run on it
    # releases the state directory's lock.
    path.write_text(path.read_text() + "not json\n")
    with pytest.raises(ValueError, match="is not a journal entry"):
        JsonlRunStore(path)
    state = tmp_path / "state"
    state.mkdir()
    (state / "journal.jsonl").write_text("not json\n{}\n")
    model = ScriptedModel([], MODES["actions"])
    workspace = tmp_path / "ws"
    workspace.mkdir()
    for _ in range(2):  # the second attempt proves the lock was released
        with pytest.raises(ValueError, match="line 1 is not a journal entry"):
            run_objective(OBJECTIVE, workspace=workspace, model=model, state_dir=state)


def test_two_writers_never_mint_the_same_step_id(tmp_path):
    path = tmp_path / "journal.jsonl"
    first = JsonlRunStore(path)
    first.create_run("r")
    second = JsonlRunStore(path)
    one, two = first.add_step("r", "a", {"n": 1}), second.add_step("r", "b", {"n": 2})
    assert one.id != two.id
    replayed = JsonlRunStore(path)
    assert {step.id: step.arguments for step in replayed.get_steps("r")} == {
        one.id: {"n": 1},
        two.id: {"n": 2},
    }


def test_one_state_directory_has_one_writer_at_a_time(greet, tmp_path):
    import fcntl

    state = tmp_path / "state"
    state.mkdir()
    holder = os.open(state / "lock", os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        model = ScriptedModel([finish("actions")], MODES["actions"])
        with pytest.raises(ValueError, match="in use by another process"):
            run_objective(OBJECTIVE, workspace=greet, model=model, state_dir=state)
        assert not (state / "journal.jsonl").exists()
    finally:
        os.close(holder)
    outcome = run_objective(OBJECTIVE, workspace=greet, model=model, state_dir=state)
    assert outcome.status == "completed"
    # Released when the run stops: another writer may take it now.
    again = os.open(state / "lock", os.O_RDWR)
    fcntl.flock(again, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.close(again)


def test_state_files_are_private_to_their_owner(greet, tmp_path):
    state = tmp_path / "xdg" / "runs" / "state"
    previous = os.umask(0o022)
    try:
        model = ScriptedModel(
            [
                say("actions", ("record_note", {"kind": "finding", "text": "x"})),
                say("actions", ("read_file", {"path": "greet.py"})),
                finish("actions"),
            ],
            MODES["actions"],
        )
        run_objective(OBJECTIVE, workspace=greet, model=model, state_dir=state, record_prompts=True)
        GuidanceInbox(state / "guidance.jsonl").post("later")
    finally:
        os.umask(previous)
    assert oct(state.stat().st_mode & 0o777) == oct(0o700)
    found = list(state.rglob("*"))
    assert {p.name for p in found} >= {"journal.jsonl", "run.json", "notes.jsonl", "prompts.jsonl"}
    for path in found:
        expected = 0o700 if path.is_dir() else 0o600
        assert oct(path.stat().st_mode & 0o777) == oct(expected), path


def test_the_in_memory_store_keeps_runs_steps_and_events():
    store = InMemoryRunStore()
    run = store.create_run("r", approval_policy="manual")
    with pytest.raises(ValueError, match="already exists"):
        store.create_run("r")
    step = store.add_step("r", "write_file", {"path": "x"})
    assert step.title == "write_file" and store.get_steps("r") == [step]
    store.set_step_state(step.id, "failed", error="nope")
    assert store.get_step(step.id).error == "nope" and store.get_step(step.id).output_refs is None
    store.set_step_state(step.id, "failed", output_refs=None)
    store.rollback()
    store.append_event("r", "x", payload={"t": (1, 2)})
    assert store.events("r")[0]["payload_json"] == {"t": [1, 2]}
    assert store.get_run("missing") is None and store.get_steps("missing") == []
    assert store.runs() == [run] and run.approval_policy == "manual"


def test_file_state_helpers_round_trip(tmp_path):
    observations = FileObservations(tmp_path / "obs")
    ref = observations.put("hello world")
    assert observations.size(ref) == 11 and observations.read(ref, 6, 5) == "world"
    assert FileObservations(tmp_path / "obs").put("next") == "obs-2"
    for bad in ("obs-99", "../x", "obs-1/../../etc"):
        with pytest.raises(KeyError):
            observations.size(bad)
    checkpoints = FileCheckpoints(tmp_path / "cp")
    assert checkpoints.load("r") is None
    checkpoints.save("r", {"a": 1})
    assert checkpoints.load("r") == {"a": 1}
    (next((tmp_path / "cp").glob("checkpoint-*.json"))).write_text("[1]")
    with pytest.raises(TypeError, match="checkpoint"):
        checkpoints.load("r")
    notebook = JsonlNotebook(tmp_path / "notes.jsonl")
    notebook.add(Note("s1", "finding", "x"))
    notebook.add(Note("s1", "finding", "again"))
    assert JsonlNotebook(tmp_path / "notes.jsonl").notes() == (Note("s1", "finding", "x"),)
    inbox = GuidanceInbox(tmp_path / "g.jsonl")
    gid = inbox.post("  change course  ")
    assert [g.text for g in inbox.pending()] == ["change course"]
    inbox.applied([gid])
    assert inbox.pending() == []
    with pytest.raises(ValueError, match="needs text"):
        inbox.post("  ")
    (tmp_path / "g.jsonl").write_text((tmp_path / "g.jsonl").read_text() + "[1]\ncut sh")
    assert GuidanceInbox(tmp_path / "g.jsonl").pending() == []


def test_recording_model_passes_through_capabilities_and_replies(tmp_path):
    inner = ScriptedModel([ModelReply("ok")], MODES["json"])
    recording = RecordingModel(inner, tmp_path / "p.jsonl")
    assert recording.capabilities == MODES["json"]
    from slimx_agent.model import ModelMessage

    reply = recording.complete(
        ModelRequest("decide", (ModelMessage("user", "hi"),), reply_schema={})
    )
    assert reply.text == "ok" and read_lines(tmp_path / "p.jsonl")[0]["json"] is True


# --------------------------------------------------------------------------- run_objective checks


def test_a_state_directory_inside_the_workspace_is_found_by_identity_not_spelling(
    greet, tmp_path, monkeypatch
):
    # A second spelling of the workspace (on a case-insensitive filesystem, "WS" for "ws"; here
    # a link, with path resolution that keeps spellings as given) still names the workspace.
    alias = tmp_path / "alias"
    alias.symlink_to(greet, target_is_directory=True)
    monkeypatch.setattr(Path, "resolve", lambda self, strict=False: self.absolute())
    model = ScriptedModel([], MODES["actions"])
    with pytest.raises(ValueError, match="outside the workspace"):
        run_objective(OBJECTIVE, workspace=greet, model=model, state_dir=alias / "state")
    assert not (greet / "state").exists()


def test_run_objective_refuses_unsafe_or_inconsistent_setups(greet, tmp_path):
    model = ScriptedModel([], MODES["actions"])
    with pytest.raises(ValueError, match="objective is required"):
        run_objective("  ", workspace=greet, model=model)
    with pytest.raises(ValueError, match="outside the workspace"):
        run_objective(OBJECTIVE, workspace=greet, model=model, state_dir=greet / ".state")
    with pytest.raises(ValueError, match="need a state directory"):
        run_objective(OBJECTIVE, workspace=greet, model=model, resume=True)
    with pytest.raises(ValueError, match="no run to resume"):
        run_objective(
            OBJECTIVE, workspace=greet, model=model, state_dir=tmp_path / "s", resume=True
        )
    with pytest.raises(ValueError, match="finish check is empty"):
        run_objective(
            OBJECTIVE,
            workspace=greet,
            model=model,
            runner=runner_double.ScriptedRunner(),
            check="  ",
        )
    with pytest.raises(ValueError, match="need run_commands"):
        reference_mandate(OBJECTIVE, allowed_commands=("make",))
    state = tmp_path / "used"
    blocked = ScriptedModel([ModelRefused("stop")], MODES["actions"])
    run_objective(OBJECTIVE, workspace=greet, model=blocked, state_dir=state)
    with pytest.raises(ValueError, match="already exists"):
        run_objective(OBJECTIVE, workspace=greet, model=model, state_dir=state)
    with pytest.raises(ValueError, match="objective differs"):
        run_objective("Another goal.", workspace=greet, model=model, state_dir=state, resume=True)
    (state / "run.json").write_text("[]")
    with pytest.raises(ValueError, match="not a run configuration"):
        load_config(state)
    (state / "run.json").unlink()
    with pytest.raises(ValueError, match="no run to resume"):
        load_config(state)
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "run.json").write_text(json.dumps({"objective": OBJECTIVE}))
    with pytest.raises(ValueError, match="no run to resume"):
        run_objective(OBJECTIVE, workspace=greet, model=model, state_dir=empty, resume=True)


def test_a_finish_without_a_check_is_accepted_and_says_so(greet):
    store = InMemoryRunStore()
    host = ReferenceHost(
        store,
        reference_mandate(OBJECTIVE),
        FileObservations(greet.parent / "o"),
        workspace=Workspace(greet),
    )
    run = store.create_run()
    verdict = host.verify_finish(run, Decision("finish", "d1", reason="done"))
    assert verdict.accepted and "without a check" in verdict.reason and not host.verified
    assert host.observation_text(run, store.add_step(run.id, "x", {})) is None
    step = store.add_step(run.id, "x", {})
    store.set_step_state(step.id, "completed", output_refs={"observation": "obs-404"})
    assert host.observation_text(run, store.get_step(step.id)) is None
    assert host.retry(run, step).status == "pending"


def test_a_failed_check_on_an_unchanged_workspace_rejects_the_finish(greet):
    store = InMemoryRunStore()
    root = Workspace(greet)
    host = ReferenceHost(
        store,
        reference_mandate(OBJECTIVE, run_commands=True, check=CHECK),
        FileObservations(greet.parent / "o"),
        workspace=root,
        check=CHECK,
    )
    run = store.create_run()
    first = host.verify_finish(run, Decision("finish", "d1", reason="done"))
    assert first.deferred and not first.accepted
    (check,) = store.get_steps(run.id)
    assert check.origin == "check" and check.meta["workspace"] == workspace_digest(root)
    store.set_step_state(check.id, "completed", output_refs={"exit_code": 1})
    # The finish the check was queued for is rejected on its result.
    again = host.verify_finish(run, Decision("finish", "d1", reason="done"))
    assert not again.accepted and not again.deferred and "exit code 1" in again.reason
    # A later finish runs a check that did not pass again, even on the same content.
    second = host.verify_finish(run, Decision("finish", "d2", reason="done"))
    assert second.deferred and len(store.get_steps(run.id)) == 2
    *_, rerun = store.get_steps(run.id)
    store.set_step_state(rerun.id, "completed", output_refs={"exit_code": 0})
    # A check that passed on the content as it is verifies a later finish without running.
    third = host.verify_finish(run, Decision("finish", "d3", reason="done"))
    assert third.accepted and len(store.get_steps(run.id)) == 2
    (greet / "greet.py").write_text("changed")
    fourth = host.verify_finish(run, Decision("finish", "d4", reason="done"))
    assert fourth.deferred and len(store.get_steps(run.id)) == 3


def test_the_workspace_digest_follows_content_and_links(greet):
    root = Workspace(greet)
    before = workspace_digest(root)
    (greet / "link").symlink_to("greet.py")
    linked = workspace_digest(root)
    assert linked != before
    (greet / ".git").mkdir()
    (greet / ".git" / "x").write_text("by its size and time")
    with_git = workspace_digest(root)
    assert with_git != linked  # metadata directories count, by size and modification time
    os.mkfifo(greet / "pipe")  # named, never read
    assert workspace_digest(root) != with_git


# --------------------------------------------------------------------------- the command line


def _cli(
    argv: list[str], replies: list[Any] | None = None, mode: str = "actions"
) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    factory: Callable[[Any], Any] | None = None
    if replies is not None:
        model = ScriptedModel(replies, MODES[mode])
        factory = lambda args: model
    code = cli.main(argv, model_factory=factory, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def test_the_commands_flag_says_plainly_what_it_does():
    help_text = " ".join(
        cli.build_parser()._subparsers._group_actions[0].choices["run"].format_help().split()
    )
    assert "--runner MODULE_OR_PATH:CALLABLE" in help_text
    assert "ON THIS MACHINE, AS THIS USER, WITH NO ISOLATION" in help_text


def test_cli_refuses_commands_without_the_flag_and_the_flag_without_an_allowance(greet, tmp_path):
    base = [
        "run",
        "--workspace",
        str(greet),
        "--objective",
        OBJECTIVE,
        "--state-dir",
        str(tmp_path / "s"),
    ]
    code, _, err = _cli([*base, "--allow-command", "make"], [])
    assert code == cli.EXIT_USAGE and "with --runner" in err
    code, _, err = _cli([*base, "--check", "make test"], [])
    assert code == cli.EXIT_USAGE and "never runs a command itself" in err
    code, _, err = _cli([*base, "--runner", runner_double.SPEC], [])
    assert code == cli.EXIT_USAGE and "at least one --allow-command" in err
    code, _, err = _cli(["run", "--workspace", str(greet), "--state-dir", str(tmp_path / "s")], [])
    assert code == cli.EXIT_USAGE and "--objective" in err
    code, _, err = _cli([*base, "--resume"], [])
    assert code == cli.EXIT_USAGE and "no run to resume" in err


def test_cli_runs_an_objective_with_a_verified_finish(greet, tmp_path):
    objective_file = tmp_path / "objective.txt"
    objective_file.write_text(OBJECTIVE)
    fix = {"path": "greet.py", "old_text": '"Hello " + name', "new_text": '"Hello, " + name + "!"'}
    code, out, err = _cli(
        [
            "run",
            "--workspace",
            str(greet),
            "--objective-file",
            str(objective_file),
            "--state-dir",
            str(tmp_path / "s"),
            "--runner",
            example_runner.spec(),
            "--check",
            "python -m unittest -q",
            "--max-actions",
            "20",
        ],
        [
            say("actions", ("edit_file", fix)),
            say("actions", ("record_note", {"kind": "finding", "text": "the comma was missing"})),
            # Deferred, the check passes, and the host's verdict completes the run: no second
            # finish is asked of the model.
            finish("actions", "fixed the greeting"),
        ],
    )
    assert code == cli.EXIT_COMPLETED, err
    assert "Mandate:" in err and "no isolation" in err
    assert "completed" in out and "Verified by the finish check." in out
    assert "  - greet.py: changed (" in out
    assert "finish check `python -m unittest -q` passed, last of 1 runs" in out
    assert (
        "The model's claim (its own summary, not checked against the records above): "
        "fixed the greeting" in out
    )
    assert "[finding] the comma was missing" in out


def test_cli_pauses_takes_guidance_and_resumes_with_a_revised_mandate(greet, tmp_path):
    state = str(tmp_path / "s")
    base = ["run", "--workspace", str(greet), "--state-dir", state]
    code, out, _ = _cli(
        [*base, "--objective", OBJECTIVE, "--max-actions", "1", "--scope", "docs/**"],
        [
            say("actions", ("read_file", {"path": "greet.py"})),
            say("actions", ("write_file", {"path": "README.md", "content": "# greet"})),
        ],
    )
    assert code == cli.EXIT_RESUMABLE
    assert "Paused (budget_exhausted)" in out and "--resume" in out
    # A resume never changes the mandate: a budget flag is refused, naming `revise`.
    code, _, err = _cli([*base, "--resume", "--max-actions", "5"], [])
    assert code == cli.EXIT_USAGE and "slimx-agent revise" in err
    # A larger budget, revised: the write outside docs/** now waits for a member (the model is
    # not asked).
    code, out, _ = _cli(["revise", "--state-dir", state, "--max-actions", "5"])
    assert code == cli.EXIT_COMPLETED and "max_actions 1 -> 5" in out
    code, out, _ = _cli([*base, "--resume", "--json"], [])
    assert code == cli.EXIT_RESUMABLE
    body = json.loads(out)
    assert body["status"] == "awaiting_approval"
    assert body["asked"][0]["reason_code"] == "out_of_scope"
    code, out, _ = _cli(["guide", "--state-dir", state, "Keep the README short."])
    assert code == cli.EXIT_COMPLETED and "posted" in out

    def guided(request: ModelRequest) -> ModelReply:
        # The guidance closed the parked write; the decider writes it again as guided.
        assert "Keep the README short." in _system(request)
        assert "superseded_by_guidance" in _user(request)
        return say("actions", ("write_file", {"path": "README.md", "content": "# greet"}))

    code, out, _ = _cli(["revise", "--state-dir", state, "--scope", "**"])
    assert code == cli.EXIT_COMPLETED
    code, out, _ = _cli([*base, "--resume"], [guided, finish("actions", "README written")])
    assert code == cli.EXIT_COMPLETED, out
    assert (greet / "README.md").read_text() == "# greet"
    assert "Finished on the model's word" in out
    code, _, err = _cli(["guide", "Nothing to guide"])
    assert code == cli.EXIT_USAGE and "--state-dir or --workspace" in err


def test_cli_resume_of_a_checked_run_must_name_its_stored_runner(greet, tmp_path):
    state = tmp_path / "s"
    base = ["run", "--workspace", str(greet), "--state-dir", str(state)]
    code, _, _ = _cli(
        [
            *base,
            "--objective",
            OBJECTIVE,
            "--runner",
            runner_double.SPEC,
            "--check",
            "python -m unittest -q",
        ],
        [ModelRefused("pause")],
    )
    assert code == cli.EXIT_RESUMABLE
    assert load_config(state)["runner"] == runner_double.SPEC
    code, _, err = _cli([*base, "--resume"], [])
    assert code == cli.EXIT_USAGE and "name it with --runner" in err
    assert runner_double.SPEC in err and "revise --runner" in err
    code, _, err = _cli([*base, "--resume", "--runner", runner_double.ISOLATED_SPEC], [])
    assert code == cli.EXIT_USAGE and "revise --runner" in err
    code, _, err = _cli(
        [*base, "--resume", "--runner", runner_double.SPEC, "--allow-command", "git status"], []
    )
    assert code == cli.EXIT_USAGE and "--allow-command would change" in err
    code, _, err = _cli(
        [*base, "--resume", "--runner", runner_double.SPEC], [ModelRefused("again")]
    )
    assert code == cli.EXIT_RESUMABLE, err
    assert f"host runner {runner_double.SPEC}" in err
    allowed = load_config(state)["mandate"]["scope"]["allowed_commands"]
    assert allowed == ["=python -m unittest -q"]  # the finish check, exactly


def test_cli_explains_a_missing_model_library_or_provider(greet, tmp_path, monkeypatch):
    base = [
        "run",
        "--workspace",
        str(greet),
        "--objective",
        OBJECTIVE,
        "--state-dir",
        str(tmp_path / "s"),
    ]
    code, _, err = _cli(base)
    assert code == cli.EXIT_USAGE and "--provider and --model are required" in err
    real_import = __import__("importlib").import_module

    def no_slimx(name: str, *args: Any) -> Any:
        if name == "slimx":
            raise ImportError("no slimx")
        return real_import(name, *args)

    monkeypatch.setattr("importlib.import_module", no_slimx)
    code, _, err = _cli([*base, "--provider", "openai", "--model", "m"])
    assert code == cli.EXIT_USAGE and "pip install 'slimx-agent[slimx]'" in err
    monkeypatch.setattr("importlib.import_module", real_import)

    def unknown(name: str) -> Any:
        raise KeyError(name)

    monkeypatch.setitem(sys.modules, "slimx", type("Slimx", (), {"describe_provider": unknown}))
    code, _, err = _cli([*base, "--provider", "nowhere", "--model", "m"])
    assert code == cli.EXIT_USAGE and "cannot use provider 'nowhere'" in err


def test_the_default_state_directory_follows_xdg(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    path = cli.default_state_dir(tmp_path / "ws")
    assert path.parent == tmp_path / "slimx-agent" / "runs" and len(path.name) == 16
    monkeypatch.delenv("XDG_STATE_HOME")
    assert ".local/state/slimx-agent/runs" in str(cli.default_state_dir("ws"))


def test_outcomes_describe_themselves():
    from slimx_agent.reference import AskedAction

    args = type("A", (), {"json": False, "workspace": "ws"})()
    outcome = RunOutcome("r", "paused", reason_code="no_progress", reason="stuck", detail="d")
    assert outcome.resumable and outcome.to_json()["reason_code"] == "no_progress"
    out = io.StringIO()
    cli._report(outcome, args, out)
    assert "Paused (no_progress): stuck\n  d" in out.getvalue()
    assert not RunOutcome("r", "failed").resumable
    waiting = RunOutcome(
        "r",
        "awaiting_approval",
        asked=(AskedAction("s2", "write_file", "out_of_scope", "outside", '{"path": "x"}'),),
    )
    out = io.StringIO()
    cli._report(waiting, args, out)
    assert '  - s2 write_file {"path": "x"}: outside' in out.getvalue()
    out = io.StringIO()
    cli._report(RunOutcome("r", "completed"), args, out)
    assert "Summary" not in out.getvalue() and "Finished on the model's word" in out.getvalue()


def test_cli_reports_run_setup_errors_and_finds_the_default_state_dir(greet, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    code, _, err = _cli(["guide", "--workspace", str(greet), "Hello"])
    assert code == cli.EXIT_USAGE and "no run to resume" in err
    base = ["run", "--workspace", str(greet)]
    code, _, _ = _cli([*base, "--objective", OBJECTIVE], [ModelRefused("pause")])
    assert code == cli.EXIT_RESUMABLE
    assert (cli.default_state_dir(greet) / "run.json").is_file()
    code, out, _ = _cli(["guide", "--workspace", str(greet), "Hello"])
    assert code == cli.EXIT_COMPLETED and "posted" in out
    code, _, err = _cli([*base, "--resume", "--objective", "Something else."], [])
    assert code == cli.EXIT_USAGE and "objective differs" in err


def test_the_finish_check_is_offered_as_that_exact_command_never_as_a_prefix(greet):
    from slimx_agent.actions import command_allowed

    mandate = reference_mandate(OBJECTIVE, run_commands=True, check=CHECK)
    assert mandate.scope.allowed_commands == ("=python -m unittest -q",)
    allowed = mandate.scope.allowed_commands
    assert command_allowed("python -m unittest -q", allowed)
    assert not command_allowed("python -m unittest -q -k x", allowed)
    assert not command_allowed("python -m unittest", allowed)
    assert command_allowed("python -m unittest -q", allowed, settings=())
    assert not command_allowed("python -m unittest -q", allowed, settings=("env X",))
    assert "exactly python -m unittest -q (nothing appended, no added environment" in (
        describe_mandate(mandate)
    )
    assert mandate.grants == frozenset({"code_write"})
    assert StrategySettings().max_model_turns >= 2


@pytest.mark.parametrize("saved", [False, True])
def test_interrupted_proposal_spends_one_attempt_and_never_runs_uncommitted(
    greet, tmp_path, monkeypatch, saved
):
    from slimx_agent.objective import DecisionOutcomeUnknown

    state = tmp_path / "state"
    tight = reference_mandate(OBJECTIVE, budgets=Budgets(max_decisions=1))
    write = say("actions", ("write_file", {"path": "x.txt", "content": "first"}))
    model = ScriptedModel([write, finish("actions")], MODES["actions"])
    save = FileCheckpoints.save

    def interrupt(*args):
        if saved:
            save(*args)
        raise DecisionOutcomeUnknown()

    with monkeypatch.context() as patch:
        patch.setattr(FileCheckpoints, "save", interrupt)
        first = run_objective(
            OBJECTIVE, workspace=greet, model=model, mandate=tight, state_dir=state
        )
    assert first.reason_code == "decision_unobserved"
    resumed = run_objective(
        OBJECTIVE, workspace=greet, model=model, mandate=tight, state_dir=state, resume=True
    )
    assert len(model.requests) == 1
    assert resumed.reason_code == "budget_exhausted" and resumed.decisions == 1
    assert not (greet / "x.txt").exists()
    # With more budget only a fresh proposal may run, under a new identity.
    model = ScriptedModel([write, finish("actions")], MODES["actions"])
    final = run_objective(
        OBJECTIVE,
        workspace=greet,
        model=model,
        state_dir=state,
        resume=True,
        mandate=reference_mandate(OBJECTIVE, budgets=Budgets(max_decisions=3)),
    )
    assert final.status == "completed" and final.actions == 1 and final.decisions == 3
    steps = JsonlRunStore(state / "journal.jsonl").get_steps(final.run_id)
    assert [(s.decision_id, s.status) for s in steps] == [("d1", "skipped"), ("d2", "completed")]


def test_model_call_reservation_survives_lost_reply_but_a_refusal_is_free(greet, tmp_path):
    state = tmp_path / "state"
    model = ScriptedModel(
        [ModelRefused("no entry"), RuntimeError("lost"), finish("actions")], MODES["actions"]
    )
    args = {"workspace": greet, "model": model, "max_model_calls": 1, "state_dir": state}
    assert run_objective(OBJECTIVE, **args).reason_code == "decider_blocked"
    assert run_objective(OBJECTIVE, **args, resume=True).reason_code == "decider_error"
    held = run_objective(OBJECTIVE, **args, resume=True)
    assert held.reason_code == "budget_exhausted" and len(model.requests) == 2
    assert "model-call budget" in held.reason


def test_resume_requires_compatible_strategy_before_any_pending_work(greet, tmp_path):
    state = tmp_path / "state"
    model = ScriptedModel(
        [
            say("actions", ("read_file", {"path": "greet.py"})),
            say("actions", ("write_file", {"path": "held.txt", "content": "held"})),
            finish("actions"),
        ],
        MODES["actions"],
    )
    args = {"workspace": greet, "model": model, "state_dir": state}
    tight = reference_mandate(OBJECTIVE, budgets=Budgets(max_actions=1))
    first = run_objective(OBJECTIVE, **args, mandate=tight)
    assert first.reason_code == "budget_exhausted"
    held = run_objective(
        OBJECTIVE,
        **args,
        resume=True,
        mandate=reference_mandate(OBJECTIVE),
        settings=StrategySettings(max_model_turns=2),
    )
    assert "strategy" in held.reason and held.status == "paused"
    assert len(model.requests) == 2 and not (greet / "held.txt").exists()
    assert run_objective(OBJECTIVE, **args, resume=True).status == "completed"
    assert (greet / "held.txt").read_text() == "held"


def test_interrupted_finish_recovers_queued_verification_without_another_send(
    greet, tmp_path, monkeypatch
):
    from slimx_agent.objective import LeaseLost

    (greet / "greet.py").write_text('def greet(name): return "Hello, " + name + "!"\n')
    model = ScriptedModel([finish("actions", "greeting fixed")], MODES["actions"])
    args = {
        "workspace": greet,
        "model": model,
        "state_dir": tmp_path / "state",
        "runner": _runner(),
        "check": CHECK,
        "mandate": reference_mandate(
            OBJECTIVE, run_commands=True, check=CHECK, budgets=Budgets(max_decisions=1)
        ),
    }
    verify = ReferenceHost.verify_finish

    def interrupt(*args):
        assert verify(*args).deferred
        raise LeaseLost()

    with monkeypatch.context() as patch:
        patch.setattr(ReferenceHost, "verify_finish", interrupt)
        with pytest.raises(LeaseLost):
            run_objective(OBJECTIVE, **args)
    result = run_objective(OBJECTIVE, **args, resume=True)
    assert result.verified and result.summary == "greeting fixed"
    assert result.actions == result.decisions == len(model.requests) == 1


def test_no_missing_usage_after_refusal_before_first_send(greet, tmp_path):
    model = ScriptedModel([finish("actions")], MODES["actions"])
    args = {
        "workspace": greet,
        "state_dir": tmp_path / "state",
        "max_model_calls": 1,
        "model": model,
    }
    tight = reference_mandate(OBJECTIVE, budgets=Budgets(max_tokens=1))
    first = run_objective(OBJECTIVE, **args, mandate=tight)
    assert first.reason_code == "budget_exhausted" and not model.requests
    final = run_objective(OBJECTIVE, **args, resume=True, mandate=reference_mandate(OBJECTIVE))
    assert final.status == "completed" and len(model.requests) == 1


def test_a_check_on_the_same_bytes_is_bound_to_the_accepted_fixture(greet):
    store = InMemoryRunStore()
    root = Workspace(greet)
    mandate = reference_mandate(OBJECTIVE, run_commands=True, check=CHECK)
    run = store.create_run()

    def host(version, checker=CHECK):
        return ReferenceHost(
            store,
            mandate,
            FileObservations(greet.parent / "o"),
            workspace=root,
            check=checker,
            check_inputs={"expected": version},
            objective=OBJECTIVE,
        )

    first = host("A")
    decision = Decision("finish", "d1", reason="done")
    assert first.verify_finish(run, decision).deferred
    (check,) = store.get_steps(run.id)
    store.set_step_state(check.id, "completed", output_refs={"exit_code": 0})
    assert host("A").verify_finish(run, decision).accepted
    assert host("B").evaluation(run).evidence.status == "unverified"
    assert host("A", ["different"]).evaluation(run).evidence.status == "unverified"
    assert host("B").verify_finish(run, decision).deferred
    assert len(store.get_steps(run.id)) == 2


@pytest.mark.parametrize("change", ["none", "checker", "fixture", "workspace"])
def test_interrupt_after_check_before_commit_keeps_exact_credit(
    greet, tmp_path, monkeypatch, change
):
    from slimx_agent.objective import LeaseLost

    (greet / "greet.py").write_text('def greet(name): return "Hello, " + name + "!"\n')
    model = ScriptedModel([finish("actions")], MODES["actions"])
    args = {
        "workspace": greet,
        "model": model,
        "state_dir": tmp_path / "state",
        "runner": _runner(),
        "check": CHECK,
        "check_revision": "A",
        "check_inputs": {"data": "A"},
    }
    verify = ReferenceHost.verify_finish

    def interrupt(*args):
        verdict = verify(*args)
        if verdict.accepted:
            raise LeaseLost()
        return verdict

    with monkeypatch.context() as patch:
        patch.setattr(ReferenceHost, "verify_finish", interrupt)
        with pytest.raises(LeaseLost):
            run_objective(OBJECTIVE, **args)
    if change == "checker":
        args["check_revision"] = "B"
    if change == "fixture":
        args["check_inputs"] = {"data": "B"}
    if change == "workspace":
        (greet / "extra").write_text("new input")
    result = run_objective(OBJECTIVE, **args, resume=True)
    assert result.verified and result.decisions == len(model.requests) == 1
    assert result.actions == (1 if change == "none" else 2)
    assert result.to_json()["verification"]["evidence"]["status"] == "passed"


@pytest.mark.parametrize("valid", [True, False])
@pytest.mark.parametrize("mode", ["json", "actions"])
def test_proposal_edges_survive_the_journal_and_select_external_ids(tmp_path, valid, mode):
    root = tmp_path / "workspace"
    root.mkdir()
    if valid:
        (root / "input.txt").write_text("42")
    actions = [
        {"name": "read_file", "arguments": {"path": "input.txt"}},
        {
            "name": "write_file",
            "arguments": {"path": "report.txt", "content": "42"},
            "requires": [1],
        },
        {"name": "write_file", "arguments": {"path": "other.txt", "content": "independent"}},
    ]
    reply = (
        ModelReply(json.dumps({"actions": actions, "notes": "remember this"}))
        if mode == "json"
        else ModelReply(
            "",
            tuple(
                ActionCall(a["name"], a["arguments"], requires=tuple(a.get("requires", [])))
                for a in actions
            ),
        )
    )
    model = ScriptedModel([reply, finish(mode)], MODES[mode])
    result = run_objective(
        "Report the evidence.", workspace=root, model=model, state_dir=tmp_path / "state"
    )
    assert result.status == "completed"
    assert (root / "other.txt").exists()
    assert (root / "report.txt").exists() == valid
    steps = JsonlRunStore(tmp_path / "state" / "journal.jsonl").get_steps(result.run_id)
    assert steps[1].requires_v1 == [steps[0].id]
    assert steps[1].status == ("completed" if valid else "skipped")


@pytest.mark.parametrize("requires", [[True], [2], [1, 1], [0], ["1"], "bad"])
def test_unrepresentable_prerequisites_are_rejected_before_publication(tmp_path, requires):
    action = {"name": "write_file", "arguments": {"path": "a", "content": "x"}}
    reply = ModelReply(json.dumps({"actions": [action, {**action, "requires": requires}]}))
    model = ScriptedModel([reply, finish("json")], MODES["json"])
    outcome = run_objective("Report the evidence.", workspace=tmp_path, model=model)
    assert not (tmp_path / "a").exists() and outcome.actions == 0
    assert len(model.requests) == 2


def test_prerequisite_credit_requires_complete_matching_live_bytes(tmp_path):
    store = InMemoryRunStore()
    host = ReferenceHost(
        store,
        reference_mandate("Report"),
        FileObservations(tmp_path / "o"),
        workspace=Workspace(tmp_path),
    )
    run = store.create_run()
    step = store.add_step(run.id, "write_file", {"path": "input", "content": "42"})
    assert host.prerequisite_version(run, step) is None
    store.set_step_state(step.id, "completed", output_refs={"bytes": 2})
    assert host.prerequisite_version(run, step) is None
    path = tmp_path / "input"
    path.write_text("42")
    version = host.prerequisite_version(run, step)
    assert version
    path.write_text("43")
    assert host.prerequisite_version(run, step) is None
    path.write_text("42")
    read = store.add_step(run.id, "read_file", {"path": "input"})
    store.set_step_state(
        read.id, "completed", output_refs={"bytes": 2, "sha256": version, "coverage": "partial"}
    )
    assert host.prerequisite_version(run, read) is None
    assert host.prerequisite_version(run, store.add_step(run.id, "run_command", {})) is None


def test_changed_fixture_cannot_relabel_a_queued_check(tmp_path, greet, monkeypatch):
    from slimx_agent.objective import LeaseLost

    (greet / "greet.py").write_text('def greet(name): return "Hello, " + name + "!"\n')
    model = ScriptedModel([finish("actions")], MODES["actions"])
    args = {
        "workspace": greet,
        "model": model,
        "state_dir": tmp_path / "state",
        "runner": _runner(),
        "check": CHECK,
    }
    verify = ReferenceHost.verify_finish

    def interrupt(*args):
        assert verify(*args).deferred
        raise LeaseLost()

    with pytest.raises(ValueError, match="nonempty check"):
        run_objective(OBJECTIVE, **args, check_revision=" ")
    with monkeypatch.context() as patch:
        patch.setattr(ReferenceHost, "verify_finish", interrupt)
        with pytest.raises(LeaseLost):
            run_objective(OBJECTIVE, **args, check_revision="A")
    with pytest.raises(ValueError, match="supply the current"):
        run_objective(OBJECTIVE, **args, resume=True)
    outcome = run_objective(OBJECTIVE, **args, resume=True, check_revision="B")
    assert outcome.verified and len(model.requests) == 1
    first, second = JsonlRunStore(tmp_path / "state" / "journal.jsonl").get_steps(outcome.run_id)
    assert first.status == "failed" and second.status == "completed"
    assert first.meta["claim_digest"] != second.meta["claim_digest"]
