"""Review round 5: an indexed action can be called through a provider that accepts only declared
tools, and every request fits the model's context, its tool schemas included."""

from __future__ import annotations

import json
import random
from typing import Any

import pytest

from slimx_agent import contracts
from slimx_agent.actions import ActionCatalog, ActionDescriptor, EffectLevel, Idempotency
from slimx_agent.model import ActionCall, ModelCapabilities, ModelReply, ModelRequest
from slimx_agent.native import MemoryCheckpoints, MemoryObservations, NativeDecider
from slimx_agent.objective import DeciderBudgetExhausted, DecisionContext, Observation, Proposal


class Sink:
    def __init__(self) -> None:
        self.proposals: list[Proposal] = []

    def propose(self, run: Any, decision_id: str, proposals: Any) -> list[str]:
        self.proposals.extend(proposals)
        return [f"s{len(self.proposals) - index}" for index in range(len(proposals))][::-1]


class DeclaredOnly:
    """A provider that accepts only declared tools: a call to any other tool is an error (as
    some providers answer), so the strategy must declare an action before it can be called."""

    def __init__(self, script: list[Any], capabilities: ModelCapabilities) -> None:
        self.script, self.capabilities = list(script), capabilities
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelReply:
        self.requests.append(request)
        reply = self.script.pop(0)
        reply = reply(request) if callable(reply) else reply
        declared = {spec.name for spec in request.actions}
        for call in reply.action_calls:
            if call.name not in declared:
                raise AssertionError(f"{call.name} called but not declared")
        return reply


def _probe(index: int, description: str, fields: int = 6) -> ActionDescriptor:
    return ActionDescriptor(
        f"probe_{index}",
        f"Probe {index}",
        "probe",
        "read",
        EffectLevel.L0,
        Idempotency.REPLAY_SAFE,
        description=description,
        arguments_schema={
            "type": "object",
            "properties": {
                f"field_{n}": {"type": "string", "maxLength": 100} for n in range(fields)
            },
            "additionalProperties": False,
        },
    )


def _decider(
    model: Any, descriptors: list[ActionDescriptor], **kwargs: Any
) -> NativeDecider[Any, Any]:
    return NativeDecider(
        objective="Find the needle.",
        model=model,
        catalog=ActionCatalog(contracts.GRANTABLE_TOOLS, descriptors),
        sink=Sink(),
        checkpoints=kwargs.pop("checkpoints", MemoryCheckpoints()),
        observations=kwargs.pop("observations", MemoryObservations()),
        **kwargs,
    )


def _context(names: list[str], **fields: Any) -> DecisionContext:
    return DecisionContext(
        run_id="r", iteration=1, mandate_digest="m", available_actions=tuple(names), **fields
    )


NATIVE = ModelCapabilities(native_actions=True, context_tokens=4096)

# --------------------------------------------------------------------------- P2a declared tools


def _indexed(request: ModelRequest) -> list[str]:
    """The actions the request lists in its index (named, not declared)."""
    system = request.messages[0].text
    index = system.split("More actions (call describe_action for their input):", 1)[1]
    return [line[2:].split(":", 1)[0] for line in index.split("\n\n") if line.startswith("- ")]


def test_an_indexed_action_the_model_described_is_declared_and_can_be_called():
    descriptors = [_probe(index, "Reads probe data " + "x" * 600) for index in range(30)]
    chosen: dict[str, str] = {}

    def describe(request: ModelRequest) -> ModelReply:
        indexed = _indexed(request)
        assert indexed, "the catalog is larger than the menu: some actions are only indexed"
        chosen["needle"] = indexed[-1]
        assert chosen["needle"] not in {spec.name for spec in request.actions}
        return ModelReply("", (ActionCall("describe_action", {"name": chosen["needle"]}),))

    def call(request: ModelRequest) -> ModelReply:
        assert chosen["needle"] in {spec.name for spec in request.actions}  # declared now
        arguments = {"field_0": "x", "reason": "found it"}
        return ModelReply("", (ActionCall(chosen["needle"], arguments),))

    model = DeclaredOnly([describe, call], NATIVE)
    decider = _decider(model, descriptors)
    decision = decider.decide("run", _context([d.name for d in descriptors]))
    assert decision.kind == "act"
    assert decider._sink.proposals[0].type == chosen["needle"]  # type: ignore[attr-defined]
    # It stays declared on the following decisions too (the most recent asked first).
    later = DeclaredOnly([lambda request: _finish_if_declared(request, chosen["needle"])], NATIVE)
    decider._model = later
    assert decider.decide("run", _context([d.name for d in descriptors])).kind == "finish"


def _finish_if_declared(request: ModelRequest, name: str) -> ModelReply:
    assert name in {spec.name for spec in request.actions}
    return ModelReply("", (ActionCall("finish", {"summary": "done"}),))


def test_an_action_named_in_a_call_that_cannot_be_used_is_declared_for_the_repair():
    descriptors = [_probe(index, "Reads probe data " + "x" * 600) for index in range(30)]
    needle = descriptors[-1].name

    class Lenient(DeclaredOnly):
        # This provider passes an undeclared call through once (as some do).
        def complete(self, request: ModelRequest) -> ModelReply:
            self.requests.append(request)
            reply = self.script.pop(0)
            return reply(request) if callable(reply) else reply

    def repaired(request: ModelRequest) -> ModelReply:
        assert request.purpose == "repair"
        assert needle in {spec.name for spec in request.actions}
        return ModelReply("", (ActionCall(needle, {"field_0": "x", "reason": "r"}),))

    wrong = ModelReply("", (ActionCall(needle, {"unknown": 1}),))
    decider = _decider(Lenient([wrong, repaired], NATIVE), descriptors)
    assert decider.decide("run", _context([d.name for d in descriptors])).kind == "act"


def test_the_declared_set_is_bounded_and_keeps_the_newest():
    from slimx_agent.native.decider import _MAX_DESCRIBED, _promote, _State

    state = _State(mode="actions")
    for index in range(10):
        _promote(state, [f"a{index}"])
    assert state.described == [f"a{index}" for index in range(9, 9 - _MAX_DESCRIBED, -1)]
    _promote(state, ["a5"])
    assert state.described[0] == "a5" and len(state.described) == _MAX_DESCRIBED


# --------------------------------------------------------------------------- P2b one budget


def _weight(text: str) -> int:
    """Characters at 3 per token, each character outside ASCII counted as a whole token."""
    return len(text) + 2 * sum(not char.isascii() for char in text)


def _request_size(request: ModelRequest) -> int:
    """Everything a request carries, in the budget's units (:func:`_weight`): its messages and
    each declared tool's name, description and input schema (as JSON)."""
    text = sum(_weight(message.text) for message in request.messages)
    return text + sum(
        _weight(spec.name) + _weight(spec.description) + len(json.dumps(spec.input_schema))
        for spec in request.actions
    )


class Recorder:
    """Answers with the given replies and records every request."""

    def __init__(self, replies: list[ModelReply], capabilities: ModelCapabilities) -> None:
        self.replies, self.capabilities = list(replies), capabilities
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelReply:
        self.requests.append(request)
        return self.replies.pop(0)


# ASCII, CJK, accented and mixed text (round 6: a CJK character is about a token, not a third).
_SAMPLES = (
    "lorem ipsum ",
    "検索結果の要約と次の手順 ",
    "données à vérifier ",
    "混合 mixed テキスト ",
)


def _text(chooser: random.Random, low: int, high: int) -> str:
    sample = chooser.choice(_SAMPLES)
    return (sample * (high // len(sample) + 1))[: chooser.randint(low, high)]


@pytest.mark.parametrize("seed", range(60))
def test_every_request_fits_the_budget_tool_schemas_included(seed):
    chooser = random.Random(seed)
    native, json_mode = chooser.random() < 0.5, chooser.random() < 0.5
    capabilities = ModelCapabilities(
        native_actions=native,
        json_mode=json_mode,
        context_tokens=chooser.choice([2048, 3000, 4096, 8192, 16000, 32000]),
        max_output_tokens=chooser.choice([None, 256, 1024]),
    )
    descriptors = [
        _probe(index, _text(chooser, 20, 3000), fields=chooser.randint(1, 20))
        for index in range(chooser.randint(1, 60))
    ]
    observations = MemoryObservations()
    checkpoints = MemoryCheckpoints()
    log = [
        {
            "n": n,
            "name": "probe_0",
            "arguments": _text(chooser, 0, 300),
            "status": "completed",
            "detail": _text(chooser, 0, 300),
            "reason_code": "",
            "refs": _text(chooser, 0, 200),
            "ref": None,
            "size": None,
        }
        for n in range(chooser.randint(0, 80))
    ]
    files = {
        f"src/f{n}.py": {"n": n, "ref": observations.put(_text(chooser, 0, 40_000)), "digest": "d"}
        for n in range(chooser.randint(0, 12))
    }
    mode = "actions" if native else ("json" if json_mode else "fenced")
    # The standing evidence at its largest (every command record, every changed file, a passed
    # check) and the reads asked beside the last actions (each a large observation).
    commands = {
        f"{_text(chooser, 1, 300)}{n}": {
            "n": n,
            "line": _text(chooser, 1, 400),
            "status": "completed",
            "exit": chooser.choice([0, 1, None]),
            "timed_out": False,
            "content": chooser.choice([1, 2]),
        }
        for n in range(20)
    }
    commands["check"] = {"n": 99, "line": "x", "status": "completed", "exit": 0, "content": 2}
    changed = {f"src/{_text(chooser, 1, 300)}{n}": n for n in range(50)}
    reads = [
        {"name": "read_observation", "ref": observations.put(_text(chooser, 0, 60_000))}
        for _ in range(chooser.randint(0, 8))
    ]
    checkpoints.save(
        "r",
        {
            "version": 1,
            "mode": mode,
            "notes": _text(chooser, 0, 6_000),
            "log": log,
            "guidance": [_text(chooser, 0, 2_000) for _ in range(chooser.randint(0, 8))],
            "counter": len(log) + 1,
            "files": files,
            "content": 2,
            "commands": commands,
            "changed": changed,
            "fingerprint": [],
            "reads": reads,
        },
    )
    new = tuple(
        Observation(
            f"a{n}",
            "probe_0",
            "completed",
            {"observation": observations.put(_text(chooser, 0, 60_000))},
        )
        for n in range(chooser.randint(0, 10))
    )
    finish = ModelReply("", (ActionCall("finish", {"summary": "done"}),))
    if mode != "actions":
        finish = ModelReply('{"finish": "done"}')
    read = ModelReply("", (ActionCall("describe_action", {"name": descriptors[-1].name}),))
    if mode != "actions":
        call = {"name": "describe_action", "arguments": {"name": descriptors[-1].name}}
        read = ModelReply(json.dumps({"actions": [call]}))
    model = Recorder([read, finish], capabilities)
    check = _text(chooser, 1, 400).split() or ["check"]
    decider = _decider(
        model, descriptors, observations=observations, checkpoints=checkpoints, check=check
    )
    reflection = chooser.choice(["", "no_progress", "repeated_action"])
    context = _context(
        [d.name for d in descriptors],
        observations=new,
        mandate_summary=_text(chooser, 0, 20_000),
        unavailable_actions=tuple((f"gone_{n}", _text(chooser, 0, 200)) for n in range(5)),
        finish_verdict=_text(chooser, 0, 800),
        reflection=reflection,
    )
    budget = decider._budget()
    try:
        decider.decide("run", context)
    except DeciderBudgetExhausted as refused:
        # The mandatory parts alone did not fit: no request was made at all.
        assert refused.limit == "context" and model.requests == []
        return
    budget = decider._budget()
    assert model.requests, "a request was made"
    first, *later = model.requests
    assert _request_size(first) <= budget, (seed, _request_size(first), budget)
    for request in later:
        assert _request_size(request) <= budget, (seed, _request_size(request), budget)
    assert first.purpose == ("reflect" if reflection else "decide")
    if capabilities.context_tokens >= 16_000:  # the new parts are there, not just allowed
        assert "## Where the work stands" in first.messages[1].text
        assert "passed on the current content" in first.messages[1].text


def test_later_turns_are_trimmed_oldest_first_and_parts_never_overflow():
    from slimx_agent.model import ModelMessage
    from slimx_agent.native.decider import _fit, _within

    messages = [
        ModelMessage("system", "s" * 100),
        ModelMessage("user", "u" * 100),
        ModelMessage("assistant", "a" * 300),
        ModelMessage("user", "r" * 300),
        ModelMessage("assistant", "b" * 50),
        ModelMessage("user", "q" * 50),
    ]
    fitted = _fit(messages, 400)
    assert [m.text[0] for m in fitted] == ["s", "u", "b", "("]  # the older read turn dropped
    assert "dropped to fit" in fitted[-1].text
    assert sum(len(m.text) for m in fitted) <= 400
    with pytest.raises(DeciderBudgetExhausted, match="assembled request"):
        _fit(messages[:2], 150)
    assert _within(lambda limit: "x" * (limit + 500), 100) is None  # never shrinks enough


def test_the_working_set_and_observations_stay_within_tiny_shares():
    observations = MemoryObservations()
    checkpoints = MemoryCheckpoints()
    decider = _decider(Recorder([], NATIVE), [_probe(0, "Reads.")], observations=observations)
    from slimx_agent.native.decider import _New, _State

    state = _State(mode="actions")
    state.files = {
        "gone.py": {"n": 1, "ref": "obs-404", "digest": "d"},
        "a.py": {"n": 2, "ref": observations.put("A = 1\n" * 2_000), "digest": "d"},
    }
    assert decider._working_set(state, 120) == []  # no room for any content
    shown = decider._working_set(state, 900)
    assert sum(len(part) + 2 for part in shown) <= 900 and "a.py" in shown[1]
    big = _New({"n": 3, "name": "probe_0", "status": "completed", "ref": "obs-1"}, "x" * 50_000)
    parts = decider._observation_parts([big, big], 200)
    assert sum(len(part) + 2 for part in parts) <= 200
    assert checkpoints.load("r") is None


# --------------------------------------------------------------------------- P1 --runner


def _run_with(runner: str, tmp_path: Any) -> tuple[int, str]:
    import io

    from test_reference import MODES, OBJECTIVE, ScriptedModel, finish

    from slimx_agent.reference import cli

    root = tmp_path / "ws"
    root.mkdir(exist_ok=True)
    out, err = io.StringIO(), io.StringIO()
    model = ScriptedModel([finish("actions")], MODES["actions"])
    argv = ["run", "--workspace", str(root), "--objective", OBJECTIVE]
    argv += ["--state-dir", str(tmp_path / f"s{len(list(tmp_path.iterdir()))}")]
    argv += ["--runner", runner, "--allow-command", "make"]
    code = cli.main(argv, model_factory=lambda args: model, stdout=out, stderr=err)
    return code, err.getvalue()


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("no-colon", "takes MODULE_OR_PATH:CALLABLE"),
        ("/nowhere/runner.py:make", "no file"),
        ("runner_double:SPEC", "has no callable"),
        ("runner_double:ScriptedRunner", "cannot set up"),
        ("builtins:str", "did not return a command runner"),
        ("no_such_module_anywhere:make", "no module no_such_module_anywhere"),
        ("runner_double.nothing_below:make", "no module runner_double.nothing_below"),
    ],
)
def test_the_cli_refuses_a_runner_it_cannot_set_up(tmp_path, spec, message):
    code, err = _run_with(spec, tmp_path)
    assert code == 2 and message in err, err


def test_the_cli_refuses_a_runner_file_that_is_not_python(tmp_path):
    other = tmp_path / "runner.txt"
    other.write_text("not python")
    code, err = _run_with(f"{other}:make", tmp_path)
    assert code == 2 and "cannot load" in err


def test_the_cli_names_the_runner_and_what_it_attests(tmp_path):
    code, err = _run_with("runner_double:make_runner", tmp_path)
    assert code == 0 and "it attests NO isolation" in err and "runner_double:make_runner" in err
    code, err = _run_with("runner_double:make_isolated_runner", tmp_path)
    assert code == 0 and "; it attests isolation." in err


def test_a_context_too_small_for_the_mandatory_parts_pauses_cleanly(tmp_path):
    from test_reference import MODES, OBJECTIVE, ScriptedModel, finish

    from slimx_agent.reference import run_objective

    root = tmp_path / "ws"
    root.mkdir()
    tiny = ModelCapabilities(native_actions=True, context_tokens=1024)
    model = ScriptedModel([finish("actions")], tiny)
    outcome = run_objective(OBJECTIVE, workspace=root, model=model)
    assert (outcome.status, outcome.reason_code) == ("paused", "budget_exhausted")
    assert "cannot hold the mandatory parts" in outcome.reason and model.requests == []
    assert outcome.resumable
    assert MODES  # the shared helpers stay importable
