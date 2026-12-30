"""Capacity regressions: inspect complete ModelRequests without inference."""

from __future__ import annotations

from dataclasses import replace

import pytest
from test_native import ScriptedModel, _calls, _json

from slimx_agent.actions import ActionCatalog
from slimx_agent.capabilities.workspace import READ_FILE, WRITE_FILE
from slimx_agent.contracts import GRANTABLE_TOOLS
from slimx_agent.model import ModelCapabilities, ModelRefused
from slimx_agent.native import MemoryCheckpoints, MemoryObservations, NativeDecider
from slimx_agent.objective import DeciderBudgetExhausted, DecisionContext, Guidance, Observation

LARGE = ModelCapabilities(json_mode=True, context_tokens=131072, max_output_tokens=32768)


def fixture(*, objective="Implement the requested change", capabilities=LARGE, replies=None, **kw):
    model = ScriptedModel(replies or [_json(finish="done")], capabilities)
    checkpoints, observations = MemoryCheckpoints(), MemoryObservations()
    decider = NativeDecider(
        objective=objective,
        model=model,
        catalog=ActionCatalog(GRANTABLE_TOOLS, (READ_FILE, WRITE_FILE)),
        sink=None,
        checkpoints=checkpoints,
        observations=observations,
        **kw,
    )
    return decider, model, checkpoints, observations


def context(**kw):
    return DecisionContext(run_id="r", iteration=1, mandate_digest="m", **kw)


def text(request):
    return "\n".join(message.text for message in request.messages)


@pytest.mark.parametrize("native", [False, True])
def test_one_fit_per_unchanged_request_at_assembly_and_completion(native):
    seen = []
    decider, model, _, _ = fixture(
        capabilities=replace(LARGE, native_actions=native),
        replies=[_calls(("finish", {"summary": "done"})) if native else _json(finish="done")],
        request_fits=lambda request: seen.append(request) or True,
    )
    decider.decide(None, context())
    assert len(model.requests) == 1
    assert seen == [model.requests[0], model.requests[0]]


@pytest.mark.parametrize("limit", [480, 210, 170])
def test_later_turn_fitter_checks_each_rendered_candidate_once(limit):
    from slimx_agent.model import ModelMessage
    from slimx_agent.native.decider import _fit

    messages = [
        ModelMessage("system", "Required"),
        ModelMessage("user", "context " * 64),
        ModelMessage("assistant", "read"),
        ModelMessage("user", "Observation " * 8),
    ]
    tested = []

    def accepts(candidate):
        signature = tuple(message.text for message in candidate)
        tested.append(signature)
        return sum(map(len, signature)) <= limit

    result = _fit(messages, limit, accepts=accepts, fence="read", closing="Keep this")
    assert len(tested) == len(set(tested))
    assert tuple(message.text for message in result) in tested
    assert sum(len(message.text) for message in result) <= limit
    assert result[0] == messages[0] and result[1].text.endswith("Keep this")
    assert result[-1] == messages[-1]


def test_host_can_refuse_an_immutable_first_request_after_assembly():
    checks = iter((True, False))
    decider, model, _, _ = fixture(request_fits=lambda _: next(checks))
    with pytest.raises(DeciderBudgetExhausted, match="no longer fits"):
        decider.decide(None, context())
    assert model.requests == []


def test_complete_retained_source_when_it_fits():
    decider, model, checkpoints, observations = fixture()
    source = "START_SOURCE\n" + "value = 123456789\n" * 2500 + "END_SOURCE"
    ref = observations.put(source)
    checkpoints.save(
        "r",
        {
            "version": 1,
            "mode": "json",
            "proposed": {"s1": {"name": "read_file", "path": "large.py"}},
        },
    )
    decider.decide(
        None,
        context(observations=(Observation("s1", "read_file", "completed", {"observation": ref}),)),
    )
    prompt = text(model.requests[0])
    assert source in prompt
    assert prompt.count("START_SOURCE") == 1
    assert len(model.requests) == 1


def test_full_guidance_and_objective_survive_checkpoint_and_retry():
    goal = "REQUIREMENT\n" * 9500 + "END_OBJECTIVE"
    guidance = tuple(
        Guidance(str(i), f"GUIDANCE_{i} " + "x" * 3500 + f" END_GUIDANCE_{i}") for i in range(7)
    )
    decider, model, checkpoints, _ = fixture(
        objective=goal, replies=[ModelRefused("temporarily unavailable"), _json(finish="done")]
    )
    decider.decide(None, context(guidance=guidance))
    decider.decide(None, context(guidance=guidance))
    prompt = text(model.requests[-1])
    assert goal in prompt
    for item in guidance:
        assert prompt.count(item.text) == 1
    assert len(checkpoints.load("r")["guidance"]) == 7


def test_full_recoverable_observation_when_it_fits():
    decider, model, _, observations = fixture()
    content = "HEAD\n" + "evidence-1234\n" * 2400 + "TAIL"
    ref = observations.put(content)
    decider.decide(
        None,
        context(
            observations=(Observation("s1", "run_command", "completed", {"observation": ref}),)
        ),
    )
    assert content in text(model.requests[0])


def test_required_instructions_are_never_silently_truncated():
    decider, model, _, _ = fixture(
        objective="requirement " * 10000,
        capabilities=replace(LARGE, context_tokens=8192, max_output_tokens=1024),
    )
    with pytest.raises(DeciderBudgetExhausted):
        decider.decide(None, context())
    assert model.requests == []


def test_output_allocation_is_proportionate_to_task_material():
    small, sm, _, _ = fixture()
    small.decide(None, context())
    big, bm, cp, obs = fixture(objective="Produce a coherent implementation")
    ref = obs.put("source\n" * 4000)
    cp.save(
        "r", {"version": 1, "mode": "json", "files": {"a.py": {"n": 1, "ref": ref, "digest": "d"}}}
    )
    big.decide(None, context(available_actions=("write_file",)))
    assert sm.requests[0].max_output_tokens < bm.requests[0].max_output_tokens
    assert bm.requests[0].max_output_tokens <= LARGE.max_output_tokens


def test_only_writes_and_full_answers_can_reclaim_room_after_fitting():
    fitted = []
    decider, model, _, _ = fixture(
        replies=[_json(finish="done"), _json(finish="done")],
        request_fits=lambda request: fitted.append(request) or True,
    )
    decider.decide(None, context(available_actions=("write_file",)))
    write = model.requests[0]
    assert write.max_output_tokens < LARGE.max_output_tokens
    assert write.output_reservation and write in fitted
    decider.decide(None, context(available_actions=("read_file",)))
    assert not model.requests[1].output_reservation

    limited, port, _, _ = fixture(capabilities=replace(LARGE, max_output_tokens=512))
    limited.decide(None, context(available_actions=("write_file",)))
    assert port.requests[0].max_output_tokens == 512
    assert not port.requests[0].output_reservation


def test_exact_host_fit_can_exceed_portable_character_estimate():
    seen = []

    def fits(request):
        seen.append(request)
        return True

    goal = "a " * 10000
    decider, model, _, _ = fixture(
        objective=goal,
        capabilities=replace(LARGE, context_tokens=4096, max_output_tokens=1024),
        request_fits=fits,
    )
    decider.decide(None, context())
    assert goal.strip() in text(model.requests[0])
    assert seen


def test_output_reservation_yields_to_complete_required_input():
    def fits(request):
        return len(text(request)) + (request.max_output_tokens or 0) + 819 <= 8192

    goal = "a" * 3200
    decider, model, _, _ = fixture(
        objective=goal,
        capabilities=replace(LARGE, context_tokens=8192, max_output_tokens=2048),
        request_fits=fits,
        save_result=lambda *_: None,
    )
    decider.decide(None, context())
    assert fits(model.requests[0])
    assert goal.strip() in text(model.requests[0])
    assert model.requests[0].max_output_tokens < 2048
    assert model.requests[0].output_reservation


def test_multibyte_structured_rewrite_is_not_estimated_as_ascii():
    decider, model, cp, obs = fixture()
    ref = obs.put("漢字" * 4500)
    cp.save(
        "r", {"version": 1, "mode": "json", "files": {"a.py": {"n": 1, "ref": ref, "digest": "d"}}}
    )
    decider.decide(None, context(available_actions=("write_file",)))
    assert model.requests[0].max_output_tokens >= 9000


@pytest.mark.parametrize("value", [True, 0, -1, 1.5, "10"])
def test_admin_input_bound_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="input_budget_tokens"):
        ModelCapabilities(context_tokens=None, input_budget_tokens=value)


def test_unknown_capacity_needs_an_explicit_administrator_bound():
    with pytest.raises(ValueError, match="explicit input_budget_tokens"):
        ModelCapabilities(context_tokens=None)
    decider, model, _, _ = fixture(
        capabilities=ModelCapabilities(
            json_mode=True, context_tokens=None, input_budget_tokens=4096
        )
    )
    decider.decide(None, context(available_actions=("write_file",)))
    assert model.requests[0].max_output_tokens is None
    assert not model.requests[0].output_reservation


@pytest.mark.parametrize("limit,kind", [("", "blocked"), ("tokens", None)])
def test_host_preparation_refusal_preserves_typed_outcome(limit, kind):
    def refuses(request):
        raise ModelRefused("current policy refused", limit=limit)

    decider, model, _, _ = fixture(request_fits=refuses)
    if limit:
        with pytest.raises(DeciderBudgetExhausted) as exc:
            decider.decide(None, context())
        assert exc.value.limit == limit
    else:
        assert decider.decide(None, context()).kind == kind
    assert model.requests == []


def test_read_only_decision_does_not_reserve_output_for_command_log():
    decider, model, _, obs = fixture()
    ref = obs.put("x" * 100000)
    decider.decide(
        None,
        context(observations=(Observation("s", "run_command", "completed", {"observation": ref}),)),
    )
    assert model.requests[0].max_output_tokens < 2048


def test_exact_fit_preserves_full_source_beyond_portable_ratio():
    source = "a " * 20000
    decider, model, cp, obs = fixture(
        capabilities=replace(LARGE, context_tokens=4096, max_output_tokens=1024),
        request_fits=lambda request: True,
    )
    ref = obs.put(source)
    cp.save(
        "r", {"version": 1, "mode": "json", "files": {"a.py": {"n": 1, "ref": ref, "digest": "d"}}}
    )
    decider.decide(None, context())
    assert source in text(model.requests[0])


def test_large_collection_still_uses_available_optional_space():
    def fits(request):
        return len(text(request)) + (request.max_output_tokens or 0) + 1639 <= 16384

    decider, model, cp, obs = fixture(
        capabilities=replace(LARGE, context_tokens=16384, max_output_tokens=1024), request_fits=fits
    )
    files = {
        f"file{i}.py": {"n": i, "ref": obs.put(f"SOURCE_{i} " + "x" * 100000), "digest": "d"}
        for i in range(30)
    }
    cp.save("r", {"version": 1, "mode": "json", "files": files})
    decider.decide(None, context())
    request = model.requests[0]
    assert fits(request)
    assert "SOURCE_29" in text(request)
    assert len(text(request)) > 12000


@pytest.mark.parametrize("ceiling,room", [(2048, 768), (512, 333), (256, 512), (2048, 0), (1, 1)])
def test_fit_uses_the_reply_format_and_never_raises_the_callers_ceiling(ceiling, room):
    attempts = []

    def fits(request):
        attempts.append(request)
        return request.max_output_tokens <= room

    decider, model, _, _ = fixture(
        capabilities=replace(LARGE, max_output_tokens=ceiling),
        request_fits=fits,
    )
    if room == 0 or ceiling == 1:
        with pytest.raises(DeciderBudgetExhausted):
            decider.decide(None, context(available_actions=("read_file",)))
        assert model.requests == []
    else:
        decider.decide(None, context(available_actions=("read_file",)))
        [request] = model.requests
        assert request in attempts
        assert request.max_output_tokens == min(room, ceiling)
        assert "Implement the requested change" in text(request) and "read_file" in text(request)
    assert all(0 < req.max_output_tokens <= ceiling for req in attempts)


@pytest.mark.parametrize(
    "cap,minimum,room", [(4096, 1400, 3000), (None, 120, 768), (768, 900, 4096)]
)
def test_measured_reply_floor_uses_the_real_cap_even_without_a_default(cap, minimum, room):
    def fits(request):
        return request.max_output_tokens is not None and request.max_output_tokens <= room

    decider, model, _, _ = fixture(
        capabilities=replace(LARGE, max_output_tokens=cap),
        minimum_reply_tokens=lambda _: minimum,
        request_fits=fits,
    )
    if cap is not None and cap < minimum:
        with pytest.raises(DeciderBudgetExhausted):
            decider.decide(None, context())
        assert not model.requests
    else:
        decider.decide(None, context())
        assert minimum <= model.requests[0].max_output_tokens <= room


def test_fitting_prefers_advertising_all_usable_actions_to_a_soft_output_target():
    offered = ("read_file", "write_file")
    wide, first, _, _ = fixture()
    wide.decide(None, context(available_actions=offered))
    available = len(text(first.requests[0])) + 439

    def fits(request):
        return len(text(request)) + request.max_output_tokens <= available

    decider, model, _, _ = fixture(request_fits=fits)
    decider.decide(None, context(available_actions=offered))
    sent = model.requests[0]
    assert len(text(sent)) == len(text(first.requests[0]))
    assert sent.max_output_tokens == 439


def test_unknown_default_can_use_an_explicit_reservation_with_host_fit_only():
    def fits(request):
        return request.max_output_tokens is not None and request.max_output_tokens <= 768

    decider, model, _, _ = fixture(
        capabilities=replace(LARGE, max_output_tokens=None),
        request_fits=fits,
    )
    decider.decide(None, context())
    assert model.requests[0].max_output_tokens == 768
