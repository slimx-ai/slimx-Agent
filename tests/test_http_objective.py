"""Objective mode over the standalone wire (protocol 2), end to end through the service."""

from __future__ import annotations

from typing import Any

import pytest
from _fake_host import FakeHost, execution_body
from fastapi import HTTPException
from fastapi.testclient import TestClient

from slimx_agent import contracts
from slimx_agent.actions import EffectLevel, Idempotency
from slimx_agent.host_client import PROTOCOL_HEADER, HostClient, HostProtocolError
from slimx_agent.http_objective import RemoteDecider, RemoteObjectiveHost
from slimx_agent.http_store import HttpRunStore, RunSnapshot, StepSnapshot
from slimx_agent.mandate import Mandate, ResourceScope, Verdict
from slimx_agent.objective import (
    AdmissionRefused,
    Decision,
    DecisionContext,
    DecisionFailed,
    DecisionOutcomeUnknown,
    Guidance,
    Observation,
)
from slimx_agent.runtime import RunProfile
from slimx_agent.service import create_app

MANDATE = Mandate(
    brief_digest="sha256:brief",
    actor="member-1",
    auto_level=EffectLevel.L2,
    grants=frozenset({"code_write"}),
    scope=ResourceScope(file_globs=("src/**",), allowed_commands=("pytest",)),
)


class ObjectiveFakeHost(FakeHost):
    """FakeHost plus the protocol-2 callbacks, driven by a script of decisions."""

    def __init__(self) -> None:
        super().__init__()
        self.mandate_wire: Any = MANDATE.to_wire()
        self.decisions: list[Any] = []
        self.guidance: list[dict[str, Any]] = []
        self.applied: list[dict[str, Any]] = []
        self.progress: Any = {"workspace_digest": "ws", "failing_checks": [], "phase": "work"}
        self.usage_answer: Any = {"tokens": None, "cost": None}
        self.finish_answer: Any = {"accepted": True}
        self.admit_status = 204
        self.admitted: list[dict[str, Any]] = []
        self.retried: list[str] = []
        self.decide_bodies: list[dict[str, Any]] = []

    def app(self):
        api = super().app()
        host = self

        @api.get("/internal/agent-host/runs/{run_id}/mandate")
        def mandate(run_id: str) -> Any:
            return host.mandate_wire

        @api.post("/internal/agent-host/runs/{run_id}/decide")
        def decide(run_id: str, body: dict) -> Any:
            host.decide_bodies.append(body)
            answer = (
                host.decisions.pop(0)
                if host.decisions
                else {"kind": "blocked", "decision_id": "dx"}
            )
            if isinstance(answer, int):
                raise HTTPException(status_code=answer, detail="decider unavailable")
            for action in answer.get("actions", []) if isinstance(answer, dict) else []:
                if isinstance(action, dict) and action.get("id") not in host.steps:
                    host.add_step(
                        run_id, action["id"], action["type"], arguments=action.get("arguments")
                    )
            return answer

        @api.get("/internal/agent-host/runs/{run_id}/guidance")
        def guidance(run_id: str) -> Any:
            return host.guidance

        @api.post("/internal/agent-host/runs/{run_id}/guidance/applied", status_code=204)
        def applied(run_id: str, body: dict) -> None:
            host.applied.append(body)
            host.guidance = []

        @api.get("/internal/agent-host/runs/{run_id}/progress")
        def progress(run_id: str) -> Any:
            return host.progress

        @api.get("/internal/agent-host/runs/{run_id}/usage")
        def usage(run_id: str) -> Any:
            return host.usage_answer

        @api.post("/internal/agent-host/runs/{run_id}/finish")
        def finish(run_id: str, body: dict) -> Any:
            return host.finish_answer

        @api.post("/internal/agent-host/runs/{run_id}/steps/{step_id}/admit")
        def admit(run_id: str, step_id: str, body: dict) -> Any:
            if host.admit_status >= 400:
                raise HTTPException(status_code=host.admit_status, detail="receipt refused")
            host.admitted.append({"step_id": step_id, **body})
            return None

        @api.post("/internal/agent-host/runs/{run_id}/steps/{step_id}/retry")
        def retry(run_id: str, step_id: str, body: dict) -> Any:
            host.retried.append(step_id)
            host.steps[step_id]["status"] = "pending"
            return host.steps[step_id]

        return api


def _action(step_id: str, step_type: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": step_id,
        "type": step_type,
        "title": step_type,
        "status": "pending",
        "requires_approval": False,
        "arguments": arguments,
    }


def _objective_host() -> ObjectiveFakeHost:
    host = ObjectiveFakeHost()
    host.add_run("r1", allowed_tools_json=["code_write"], drive_mode="objective")
    return host


def _service(host: FakeHost) -> TestClient:
    return TestClient(create_app(host_client=HostClient(client=host.transport())))


def test_the_service_drives_an_objective_run_through_protocol_2_callbacks():
    host = _objective_host()
    host.guidance = [{"id": "g1", "text": "keep it small"}]
    host.decisions = [
        {
            "kind": "act",
            "decision_id": "d1",
            "actions": [_action("a1", "run_command", {"argv": ["pytest", "-q"]})],
        },
        {"kind": "finish", "decision_id": "d2"},
    ]
    body = execution_body()
    response = _service(host).post("/agent/runs/r1/execute", json=body)
    assert response.status_code == 200, response.text
    assert response.json() == {"run_id": "r1", "status": "completed"}
    assert host.steps["a1"]["status"] == "completed"
    assert host.admitted == [
        {
            "step_id": "a1",
            "verdict": {
                "decision": "auto",
                "reason_code": "admitted",
                "level": 1,
                "idempotency": "replay_safe",
                "effect_class": "sandbox_compute",
            },
        }
    ]
    assert host.applied == [{"guidance_ids": ["g1"], "decision_id": "d1"}]
    assert host.decide_bodies[0]["profile"] == {
        "provider": "ollama",
        "model": "llama3.2",
        "base_url": None,
    }
    assert host.decide_bodies[0]["context"]["guidance_ids"] == ["g1"]
    assert host.decide_bodies[0]["context"]["mandate_digest"] == MANDATE.digest()
    # Protocol-2 callbacks carry the version header; protocol-1 callbacks are unchanged.
    for path, headers in host.callback_requests:
        objective = any(
            path.endswith(s)
            for s in (
                "/mandate",
                "/decide",
                "/guidance",
                "/guidance/applied",
                "/progress",
                "/finish",
                "/admit",
            )
        )
        assert (headers.get(PROTOCOL_HEADER.lower()) == "2") is objective, path
    assert contracts.DECISION_MADE in host.event_types("r1")
    assert host.event_types("r1")[-1] == contracts.RUN_COMPLETED


def test_health_reports_the_protocol_version():
    assert _service(FakeHost()).get("/health").json()["protocol"] == 2


@pytest.mark.parametrize(
    ("answer", "status"),
    [
        (500, 502),
        ({"kind": "act"}, 502),
        ({"kind": "teleport", "decision_id": "d"}, 502),
        ({"kind": "act", "decision_id": "d", "actions": "a1"}, 502),
        ({"kind": "act", "decision_id": "d", "independent": "yes"}, 502),
        (
            {
                "kind": "act",
                "decision_id": "d",
                "actions": [{"id": "a9", "type": "model_call", "status": "queued"}],
            },
            502,
        ),
    ],
)
def test_an_unobserved_decision_ends_the_drive_with_502_and_no_terminal_write(answer, status):
    host = _objective_host()
    host.decisions = [answer]
    response = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert response.status_code == status
    assert contracts.DECISION_MADE not in host.event_types("r1")
    assert host.runs["r1"]["status"] == "running"


def test_a_failed_host_decision_pauses_honestly():
    host = _objective_host()
    host.decisions = [{"kind": "failed", "reason": "model refused"}]
    response = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert response.json()["status"] == "paused"


def test_a_refused_admission_parks_and_other_admission_errors_end_the_drive():
    host = _objective_host()
    host.admit_status = 409
    host.decisions = [
        {
            "kind": "act",
            "decision_id": "d1",
            "actions": [_action("a1", "run_command", {"argv": ["pytest"]})],
        }
    ]
    response = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert response.json()["status"] == "awaiting_approval"
    assert contracts.MANDATE_ASKED in host.event_types("r1")
    host2 = _objective_host()
    host2.admit_status = 500
    host2.decisions = [
        {
            "kind": "act",
            "decision_id": "d1",
            "actions": [_action("a1", "run_command", {"argv": ["pytest"]})],
        }
    ]
    assert _service(host2).post("/agent/runs/r1/execute", json=execution_body()).status_code == 502


def test_an_unknown_drive_mode_is_a_409_before_any_write():
    host = FakeHost()
    host.add_run("r1", drive_mode="telepathy")
    response = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert response.status_code == 409
    assert host.events["r1"] == []


def test_the_stream_ends_cleanly_when_a_decision_is_not_observed(caplog):
    host = _objective_host()
    host.decisions = [500]
    with _service(host).stream(
        "POST", "/agent/runs/r1/execute/stream", json=execution_body()
    ) as response:
        body = "".join(response.iter_text())
    assert response.status_code == 200
    assert "agent.run.paused" not in body
    assert "drive ended early" in caplog.text


def test_a_replay_safe_action_with_a_lost_outcome_is_retried_over_the_wire():
    host = _objective_host()
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            return {"outcome": "mystery"}
        return {"outcome": "completed", "output_refs": {"exit_code": 0}}

    host.behaviors["run_command"] = flaky
    host.decisions = [
        {
            "kind": "act",
            "decision_id": "d1",
            "actions": [_action("a1", "run_command", {"argv": ["pytest"]})],
        },
        {"kind": "finish", "decision_id": "d2"},
    ]
    response = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert response.json()["status"] == "completed"
    assert host.retried == ["a1"]
    assert contracts.ACTION_RETRIED in host.event_types("r1")


# --------------------------------------------------------------------------- strict parsing


def _remote(host: ObjectiveFakeHost) -> tuple[RemoteObjectiveHost, RunSnapshot]:
    store, client = host.boundary()
    run = store.get_run("r1")
    assert run is not None
    return RemoteObjectiveHost(client), run


@pytest.mark.parametrize(
    "mandate",
    [{"brief_digest": "b"}, {"brief_digest": "b", "actor": "a", "root": True}],
)
def test_a_malformed_mandate_is_a_protocol_error(mandate):
    host = _objective_host()
    host.mandate_wire = mandate
    remote, run = _remote(host)
    with pytest.raises(HostProtocolError):
        remote.mandate(run)


@pytest.mark.parametrize(
    "items", [[{"id": "", "text": "x"}], [{"id": "g", "text": 3}], [{"text": "x"}]]
)
def test_malformed_guidance_is_a_protocol_error(items):
    host = _objective_host()
    host.guidance = items
    remote, run = _remote(host)
    with pytest.raises(HostProtocolError):
        remote.pending_guidance(run)


def test_guidance_text_is_bounded():
    host = _objective_host()
    host.guidance = [{"id": "g", "text": "x" * 10_000}]
    remote, run = _remote(host)
    assert remote.pending_guidance(run) == [Guidance("g", "x" * 4_000)]


@pytest.mark.parametrize(
    "progress",
    [
        {"workspace_digest": 1},
        {"workspace_digest": "w", "failing_checks": "a"},
        {"workspace_digest": "w", "failing_checks": [1]},
        {"workspace_digest": "w", "phase": 2},
        {"workspace_digest": "w", "evidence": None},
    ],
)
def test_a_malformed_progress_signature_is_a_protocol_error(progress):
    host = _objective_host()
    host.progress = progress
    remote, run = _remote(host)
    with pytest.raises(HostProtocolError):
        remote.progress_signature(run)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ({"tokens": None, "cost": None}, None),
        ({"tokens": 5}, (5, None)),
        ({"cost": 2}, (None, 2.0)),
    ],
)
def test_usage_is_parsed_strictly(answer, expected):
    host = _objective_host()
    host.usage_answer = answer
    remote, run = _remote(host)
    usage = remote.usage(run)
    assert (None if usage is None else (usage.tokens, usage.cost)) == expected


@pytest.mark.parametrize(
    "answer", [{"tokens": True}, {"tokens": 1.5}, {"cost": "1"}, {"cost": [1]}]
)
def test_malformed_usage_is_a_protocol_error(answer):
    host = _objective_host()
    host.usage_answer = answer
    remote, run = _remote(host)
    with pytest.raises(HostProtocolError):
        remote.usage(run)


def test_finish_admit_retry_observe_and_lease_seams():
    host = _objective_host()
    host.add_step("r1", "a1", "model_call", status="running")
    remote, run = _remote(host)
    decision: Decision[StepSnapshot] = Decision("finish", "d1")
    host.finish_answer = {"accepted": False, "reason": "checks fail"}
    verdict = remote.verify_finish(run, decision)
    assert (verdict.accepted, verdict.reason) == (False, "checks fail")
    host.finish_answer = {"accepted": "yes"}
    with pytest.raises(HostProtocolError):
        remote.verify_finish(run, decision)
    step = StepSnapshot.from_wire(host.steps["a1"])
    admitted = Verdict("auto", "admitted", EffectLevel.L0, Idempotency.REPLAY_SAFE)
    host.admit_status = 403
    with pytest.raises(AdmissionRefused):
        remote.admit(run, step, admitted)
    assert remote.retry(run, step).status == "pending"
    remote.observe(run, step, Observation("a1", "model_call", "completed"))
    remote.check_lease()


def test_the_remote_decider_maps_answers_to_decisions():
    host = _objective_host()
    store, client = host.boundary()
    run = store.get_run("r1")
    assert run is not None
    decider = RemoteDecider(client, RunProfile("ollama", "llama3.2"))
    context = DecisionContext(run_id="r1", iteration=1, mandate_digest="m")
    host.decisions = [{"kind": "blocked", "decision_id": "d1", "reason": "  "}]
    assert decider.decide(run, context) == Decision("blocked", "d1")
    host.decisions = [{"kind": "failed"}]
    with pytest.raises(DecisionFailed, match="the host decider failed"):
        decider.decide(run, context)
    host.decisions = [404]
    with pytest.raises(DecisionOutcomeUnknown):
        decider.decide(run, context)


def test_step_snapshots_carry_arguments_and_runs_their_drive_mode_strictly():
    host = _objective_host()
    host.add_step("r1", "a1", "model_call", arguments={"n": 1})
    store = HttpRunStore(HostClient(client=host.transport()))
    assert store.get_steps("r1")[0].arguments == {"n": 1}
    assert store.get_run("r1").drive_mode == "objective"  # type: ignore[union-attr]
    host.steps["a1"]["arguments"] = ["n"]
    with pytest.raises(HostProtocolError, match="must be an object or null"):
        store.get_steps("r1")
    host.runs["r1"]["drive_mode"] = 3
    with pytest.raises(HostProtocolError):
        store.get_run("r1")
