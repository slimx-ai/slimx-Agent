"""An opt-in host receives the answer before verification, separate from bounded previews."""

import json
from dataclasses import replace

import pytest
from test_native import QUEUED, WRITE, Sink, TextHost, _drive, _system
from test_objective_engine import Run, Store, _paused_on, _registry
from test_reference import MODES, OBJECTIVE, ScriptedModel, finish, say

from slimx_agent import contracts
from slimx_agent.model import ModelReply, ModelUsage
from slimx_agent.native import MemoryCheckpoints, NativeDecider
from slimx_agent.objective import FinishVerdict, Guidance, LeaseLost
from slimx_agent.reference import JsonlRunStore, run_objective

# Cross the event and decision preview limits with whitespace and multibyte content intact.
ANSWER = "  \n" + "分析 café 🌱\n" * 250 + "END OF REPORT\r\n  "


def _decider(store, model, checkpoints, **options):
    return NativeDecider(
        objective="Explain the findings.",
        model=model,
        catalog=contracts.BUILTIN_ACTIONS,
        sink=Sink(store),
        checkpoints=checkpoints,
        **options,
    )


@pytest.mark.parametrize("mode", MODES)
def test_only_the_result_sink_gets_the_full_answer_before_verification(mode):
    store = Store(Run())
    host, checkpoints = TextHost(store), MemoryCheckpoints()
    model = ScriptedModel([finish(mode, ANSWER)], MODES[mode])
    results, verified = [], []

    def save(run, decision_id, text):
        results.append((run, decision_id, text))

    def verify(run, decision):
        verified.append((decision, list(results)))
        return FinishVerdict(True)

    host.verify_finish = verify
    _drive(store, host, _decider(store, model, checkpoints, save_result=save), _registry())
    assert store.run.status == "completed"
    ((decision, at_verification),) = verified
    assert at_verification == results == [(store.run, decision.decision_id, ANSWER)]
    assert len(decision.reason) <= 2_000
    state = checkpoints.load(store.run.id)
    assert len(state["finishing"]) <= 2_000
    assert "END OF REPORT" not in repr((decision, state, store.events))
    for event in (contracts.FINISH_REQUESTED, contracts.DECISION_MADE):
        (payload,) = store.payloads(event)
        assert payload["decision_id"] == decision.decision_id
        assert payload["summary"] == ANSWER[:500]


def test_an_action_and_question_wait_for_member_guidance_before_delivery():
    store = Store(Run())
    host, checkpoints = TextHost(store), MemoryCheckpoints()
    model = ScriptedModel(
        [
            say("json", WRITE),
            say("json", ("ask_member", {"question": "Which audience?"})),
            finish("json", ANSWER),
        ],
        MODES["json"],
    )
    results = []
    decider = _decider(store, model, checkpoints, save_result=lambda *args: results.append(args))
    _drive(store, host, decider, _registry())
    assert [step.status for step in store.steps] == ["completed"]
    assert _paused_on(store)["reason_code"] == "decider_blocked"
    assert _paused_on(store)["detail"] == "Which audience?"
    assert not results
    host.guidance = [Guidance("member", "Write for teachers.")]
    _drive(store, host, decider, _registry())
    assert "Write for teachers." in _system(model.requests[-1])
    assert store.run.status == "completed"
    (claim,) = store.payloads(contracts.FINISH_REQUESTED)
    assert results == [(store.run, claim["decision_id"], ANSWER)]


def test_resume_verifies_the_deferred_claim_without_regenerating_or_resaving():
    store = Store(Run())
    model = ScriptedModel([finish("json", ANSWER)], MODES["json"])
    checkpoints, results = MemoryCheckpoints(), []

    def save(run, decision_id, text):
        results.append((run.id, decision_id, text))

    host = TextHost(store)
    host.verify_finish = lambda run, decision: QUEUED

    def stop_after_deferral():
        if store.payloads(contracts.DECISION_MADE):
            raise LeaseLost("worker stopped")

    host.check_lease = stop_after_deferral
    with pytest.raises(LeaseLost, match="worker stopped"):
        _drive(store, host, _decider(store, model, checkpoints, save_result=save), _registry())
    (claim,) = store.payloads(contracts.DECISION_MADE)
    assert claim["deferred"] and not claim["accepted"]
    assert results == [(store.run.id, claim["decision_id"], ANSWER)]
    store.run.status = "paused"
    resumed = TextHost(store)
    looked_up = []

    def verify(run, decision):
        looked_up.append((run.id, decision.decision_id))
        return FinishVerdict((*looked_up[-1], ANSWER) in results)

    resumed.verify_finish = verify
    _drive(store, resumed, _decider(store, model, checkpoints, save_result=save), _registry())
    assert store.run.status == "completed"
    assert looked_up == [(store.run.id, claim["decision_id"])]
    assert len(model.requests) == len(results) == 1


@pytest.mark.parametrize("start_with_sink", [True, False])
def test_resume_cannot_change_the_delivery_contract(start_with_sink):
    store = Store(Run())
    host, checkpoints = TextHost(store), MemoryCheckpoints()
    model = ScriptedModel(
        [say("json", ("ask_member", {"question": "Who?"})), finish("json", ANSWER)], MODES["json"]
    )
    results = []

    def decider(enabled):
        opts = {"save_result": lambda *args: results.append(args)} if enabled else {}
        return _decider(store, model, checkpoints, **opts)

    _drive(store, host, decider(start_with_sink), _registry())
    assert _paused_on(store)["reason_code"] == "decider_blocked"
    host.guidance = [Guidance("member", "Teachers.")]
    _drive(store, host, decider(not start_with_sink), _registry())
    assert _paused_on(store)["reason_code"] == "decider_failed"
    assert len(model.requests) == 1 and not results and not host.finish_calls


def test_a_replacement_after_rejected_verification_has_its_own_result_identity():
    store = Store(Run())
    host, results = TextHost(store), []
    model = ScriptedModel([finish("json", "draft"), finish("json", ANSWER)], MODES["json"])
    verdicts = iter((FinishVerdict(False, "Missing details"), FinishVerdict(True)))
    host.verify_finish = lambda run, decision: next(verdicts)
    decider = _decider(
        store, model, MemoryCheckpoints(), save_result=lambda *args: results.append(args)
    )
    _drive(store, host, decider, _registry())
    assert store.run.status == "completed"
    first, last = store.payloads(contracts.DECISION_MADE)
    assert not first["accepted"] and last["accepted"]
    assert first["decision_id"] != last["decision_id"]
    assert results == [
        (store.run, first["decision_id"], "draft"),
        (store.run, last["decision_id"], ANSWER),
    ]


@pytest.mark.parametrize(
    ("mode", "reply"),
    [
        ("json", ConnectionError("interrupted")),
        ("json", ModelReply('{"finish":', stop="length")),
        ("json", replace(finish("json", "well-formed but cut short"), stop="length")),
        ("json", say("json", WRITE, ("finish", {"summary": "invalid mixed reply"}))),
        ("json", finish("json", "\udcff")),
        ("actions", finish("actions", " \t ")),
    ],
    ids=["interrupted", "partial", "length", "action-with-finish", "bad-unicode", "blank"],
)
def test_interrupted_or_invalid_replies_never_reach_the_sink(mode, reply):
    store = Store(Run())
    host, results = TextHost(store), []
    # If a repair is allowed the model asks for help instead of proposing another finish.
    model = ScriptedModel(
        [reply, say(mode, ("ask_member", {"question": "Can you help?"}))], MODES[mode]
    )
    decider = _decider(
        store, model, MemoryCheckpoints(), save_result=lambda *args: results.append(args)
    )
    _drive(store, host, decider, _registry())
    assert store.run.status == "paused"
    assert not results and not store.payloads(contracts.FINISH_REQUESTED)
    assert not host.finish_calls and not store.steps


def test_a_failed_result_save_cannot_complete_or_disclose_the_answer():
    store = Store(Run())
    host, attempts = TextHost(store), []
    model = ScriptedModel([finish("json", ANSWER)], MODES["json"])

    def fail(run, decision_id, text):
        attempts.append(text)
        raise OSError("private save failure " + text)

    _drive(store, host, _decider(store, model, MemoryCheckpoints(), save_result=fail), _registry())
    assert attempts == [ANSWER] and store.run.status == "paused"
    assert not host.finish_calls and not store.payloads(contracts.FINISH_REQUESTED)
    assert "private save failure" not in repr(store.events)


@pytest.mark.parametrize("mode", MODES)
def test_length_stopped_write_is_metered_but_never_proposed_or_executed(mode, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    state = tmp_path / "state"
    write = ("write_file", {"path": "answer.txt", "content": "looks complete"})
    cut = replace(say(mode, write), stop="length", usage=ModelUsage(5, 3, 0.1))
    model = ScriptedModel([cut, finish(mode)], MODES[mode])
    outcome = run_objective(OBJECTIVE, workspace=workspace, model=model, state_dir=state)
    assert not (workspace / "answer.txt").exists()
    assert not JsonlRunStore(state / "journal.jsonl").get_steps(outcome.run_id)
    assert not outcome.actions and outcome.reason_code == "decider_failed"
    assert len(model.requests) == 1
    usage = json.loads((state / "usage.json").read_text())
    assert (usage["calls"], usage["tokens"], usage["cost"]) == (1, 8, 0.1)
