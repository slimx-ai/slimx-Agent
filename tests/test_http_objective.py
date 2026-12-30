"""Objective mode over the standalone wire (protocol 2), end to end through the service."""

from __future__ import annotations

from typing import Any

import pytest
from _fake_host import FakeHost, execution_body
from fastapi import HTTPException
from fastapi.testclient import TestClient

from slimx_agent import contracts
from slimx_agent.actions import EffectLevel, Idempotency, ResourceClaims, action_digest
from slimx_agent.host_client import PROTOCOL_HEADER, HostClient, HostProtocolError
from slimx_agent.http_objective import RemoteDecider, RemoteObjectiveHost
from slimx_agent.http_store import HttpRunStore, RunSnapshot, StepSnapshot
from slimx_agent.mandate import Budgets, Mandate, ResourceScope, Verdict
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
        self.claims: dict[str, Any] = {}

    def app(self):
        api = super().app()
        host = self

        @api.get("/internal/agent-host/runs/{run_id}/steps/{step_id}/claims")
        def claims(run_id: str, step_id: str) -> Any:
            return host.claims.get(step_id)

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
                    row = host.add_step(
                        run_id, action["id"], action["type"], arguments=action.get("arguments")
                    )
                    if "requires_v1" in action:
                        row["requires_v1"] = action["requires_v1"]
                        row["verified_input_version_v1"] = action.get("verified_input_version_v1")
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
    effective = MANDATE.effective("auto_complete")
    assert host.admitted == [
        {
            "step_id": "a1",
            "verdict": {
                "decision": "auto",
                "reason_code": "admitted",
                "level": 1,
                "idempotency": "replay_safe",
                "effect_class": "sandbox_compute",
                "mandate_digest": effective.digest(),
                "action_digest": action_digest("run_command", {"argv": ["pytest", "-q"]}),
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
    assert host.decide_bodies[0]["context"]["mandate_digest"] == effective.digest()
    # Every callback, plan-mode ones included, carries the protocol version.
    assert host.callback_requests
    for path, headers in host.callback_requests:
        assert headers.get(PROTOCOL_HEADER.lower()) == "2", path
    assert contracts.DECISION_MADE in host.event_types("r1")
    assert host.event_types("r1")[-1] == contracts.RUN_COMPLETED


def test_health_reports_the_protocol_version():
    assert _service(FakeHost()).get("/health").json()["protocol"] == 2


@pytest.mark.parametrize(
    "answer",
    [
        500,
        {"kind": "act"},
        {"kind": "teleport", "decision_id": "d"},
        {"kind": "act", "decision_id": "d", "actions": "a1"},
        {"kind": "act", "decision_id": "d", "independent": "yes"},
        {
            "kind": "act",
            "decision_id": "d",
            "actions": [{"id": "a9", "type": "model_call", "status": "queued"}],
        },
    ],
)
def test_an_unobserved_decision_pauses_with_a_typed_reason_and_records_no_decision(answer):
    host = _objective_host()
    host.decisions = [answer]
    response = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert response.status_code == 200
    assert response.json()["status"] == "paused"
    assert contracts.DECISION_MADE not in host.event_types("r1")
    paused = [e for e in host.events["r1"] if e["type"] == contracts.RUN_PAUSED][-1]
    assert paused["payload_json"]["reason_code"] == "decision_unobserved"


@pytest.mark.parametrize("kind", ["finish", "blocked"])
def test_a_non_act_decision_carrying_actions_is_refused_at_the_wire(kind):
    host = _objective_host()
    host.decisions = [
        {"kind": kind, "decision_id": "d1", "actions": [_action("a9", "model_call", {})]}
    ]
    response = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert response.json()["status"] == "paused"
    assert contracts.DECISION_MADE not in host.event_types("r1")
    assert contracts.RUN_COMPLETED not in host.event_types("r1")
    paused = [e for e in host.events["r1"] if e["type"] == contracts.RUN_PAUSED][-1]
    assert paused["payload_json"]["reason_code"] == "decision_unobserved"
    # The action the host persisted with it never ran under that decision.
    assert host.steps["a9"]["status"] == "pending"
    assert not any(path.endswith("/invoke") for _m, path in host.callback_log)


def test_a_new_engine_with_an_old_host_fails_closed_before_any_write():
    host = FakeHost()  # protocol 1 only: no objective callbacks
    host.add_run("r1", allowed_tools_json=["code_write"], drive_mode="objective")
    response = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert response.status_code == 409
    assert "protocol 2" in response.json()["detail"]
    assert host.events["r1"] == [] and host.runs["r1"]["status"] == "planned"
    assert not any(path.endswith("/invoke") for _m, path in host.callback_log)


class HeaderStrippingClient:
    """Plays an engine that predates protocol 2: its callbacks carry no protocol header."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def request(self, method: str, url: str, **kwargs: Any) -> Any:
        headers = {k: v for k, v in (kwargs.pop("headers", None) or {}).items()}
        headers.pop(PROTOCOL_HEADER, None)
        return self.inner.request(method, url, headers=headers, **kwargs)


class GatingHost(ObjectiveFakeHost):
    """A protocol-2 host that serves an objective run only to protocol-2 callbacks, because an
    older engine would ignore ``drive_mode`` and drive the run as a plan."""

    def app(self):
        api = super().app()
        host = self

        @api.middleware("http")
        async def gate(request, call_next):
            run = host.runs.get("r1", {})
            if (
                request.url.path.startswith("/internal/agent-host/")
                and run.get("drive_mode") == "objective"
                and request.headers.get(PROTOCOL_HEADER) != "2"
            ):
                from fastapi.responses import JSONResponse

                return JSONResponse(
                    status_code=409, content={"detail": "objective run needs protocol 2"}
                )
            return await call_next(request)

        return api


def test_an_old_engine_is_refused_by_a_host_that_gates_objective_runs_on_the_header():
    host = GatingHost()
    host.add_run("r1", allowed_tools_json=["code_write"], drive_mode="objective")
    host.add_step("r1", "s1", "run_command", arguments={"argv": ["pytest"]})
    old = HostClient(client=HeaderStrippingClient(host.transport()))
    response = TestClient(create_app(host_client=old)).post(
        "/agent/runs/r1/execute", json=execution_body()
    )
    assert response.status_code == 409
    assert host.steps["s1"]["status"] == "pending"
    assert host.events["r1"] == []
    # The same host serves the run to an engine that speaks protocol 2.
    host.decisions = [{"kind": "finish", "decision_id": "d1"}]
    host.steps["s1"]["status"] = "skipped"
    assert (
        _service(host).post("/agent/runs/r1/execute", json=execution_body()).json()["status"]
        == "completed"
    )


def test_a_staged_write_is_checked_against_host_resolved_claims_over_the_wire():
    host = _objective_host()
    host.claims["a1"] = {"writes": ["tests/t.py"]}
    host.mandate_wire = Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=EffectLevel.L2,
        grants=frozenset({"code_write"}),
        scope=ResourceScope(file_globs=("src/**",), protected_paths=("tests/**",)),
    ).to_wire()
    host.decisions = [
        {"kind": "act", "decision_id": "d1", "actions": [_action("a1", "apply_patch_sandbox", {})]}
    ]
    response = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert response.json()["status"] == "awaiting_approval"
    asked = [e for e in host.events["r1"] if e["type"] == contracts.MANDATE_ASKED][-1]
    assert asked["payload_json"]["reason_code"] == "protected_path"


@pytest.mark.parametrize("scope", [None, {}, {"file_globs": [], "allowed_commands": []}])
@pytest.mark.parametrize(
    ("step_type", "arguments", "code"),
    [
        ("write_file", {"path": "src/a.py"}, "out_of_scope"),
        ("run_command", {"argv": ["pytest"]}, "command_not_in_scope"),
    ],
)
def test_a_host_mandate_that_omits_scope_asks_for_every_write_and_command(
    scope, step_type, arguments, code
):
    host = _objective_host()
    wire: dict[str, Any] = {
        "brief_digest": "sha256:brief",
        "actor": "member-1",
        "auto_level": 2,
        "grants": ["code_write"],
    }
    if scope is not None:
        wire["scope"] = scope
    host.mandate_wire = wire
    host.decisions = [
        {"kind": "act", "decision_id": "d1", "actions": [_action("a1", step_type, arguments)]}
    ]
    response = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert response.json()["status"] == "awaiting_approval"
    assert host.admitted == []
    asked = [e for e in host.events["r1"] if e["type"] == contracts.MANDATE_ASKED][-1]
    assert asked["payload_json"]["reason_code"] == code


@pytest.mark.parametrize(
    "claims",
    [{"writes": "a"}, {"files": [1]}, {"trees": "x"}, {"commands": [1]}, {"destinations": None}],
)
def test_malformed_claims_are_a_protocol_error(claims):
    host = _objective_host()
    host.add_step("r1", "a1", "apply_patch_sandbox", arguments={})
    host.claims["a1"] = claims
    remote, run = _remote(host)
    with pytest.raises(HostProtocolError):
        remote.resolve_claims(run, StepSnapshot.from_wire(host.steps["a1"]))


def test_unresolvable_claims_are_none():
    host = _objective_host()
    host.add_step("r1", "a1", "apply_patch_sandbox", arguments={})
    remote, run = _remote(host)
    assert remote.resolve_claims(run, StepSnapshot.from_wire(host.steps["a1"])) is None
    host.claims["a1"] = {"files": ["src/a.py"], "trees": ["src/gen"]}
    resolved = remote.resolve_claims(run, StepSnapshot.from_wire(host.steps["a1"]))
    assert resolved == ResourceClaims(writes=("src/a.py",), trees=("src/gen",))
    # "writes" does not say which kind its paths are: read as trees (fail closed).
    host.claims["a1"] = {"writes": ["src/a.py"]}
    resolved = remote.resolve_claims(run, StepSnapshot.from_wire(host.steps["a1"]))
    assert resolved == ResourceClaims(trees=("src/a.py",))


def test_a_staged_file_marked_as_a_file_is_admitted_beside_a_protected_glob():
    host = _objective_host()
    host.mandate_wire = Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=EffectLevel.L2,
        grants=frozenset({"code_write"}),
        scope=ResourceScope(file_globs=("src/**",), protected_paths=("**/.env*",)),
    ).to_wire()
    host.decisions = [
        {"kind": "act", "decision_id": "d1", "actions": [_action("a1", "apply_patch_sandbox", {})]},
        {"kind": "finish", "decision_id": "d2"},
    ]
    host.claims["a1"] = {"files": ["src/main.py"]}
    response = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert response.json()["status"] == "completed"
    # The same path with its kind unstated is a tree: a directory could hold a .env file.
    host2 = _objective_host()
    host2.mandate_wire = host.mandate_wire
    host2.decisions = [
        {"kind": "act", "decision_id": "d1", "actions": [_action("a1", "apply_patch_sandbox", {})]}
    ]
    host2.claims["a1"] = {"writes": ["src/main.py"]}
    response2 = _service(host2).post("/agent/runs/r1/execute", json=execution_body())
    assert response2.json()["status"] == "awaiting_approval"
    asked = [e for e in host2.events["r1"] if e["type"] == contracts.MANDATE_ASKED][-1]
    assert asked["payload_json"]["reason_code"] == "protected_path"


def test_a_host_mandate_error_other_than_a_missing_route_propagates():
    host = _objective_host()
    host.mandate_wire = None
    remote, run = _remote(host)
    with pytest.raises(HostProtocolError):
        remote.mandate(run)


def test_a_failed_host_decision_pauses_honestly():
    host = _objective_host()
    host.decisions = [{"kind": "failed", "reason": "model refused"}]
    response = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert response.json()["status"] == "paused"


def test_a_refused_admission_parks_and_other_admission_errors_pause_the_run():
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
    response2 = _service(host2).post("/agent/runs/r1/execute", json=execution_body())
    assert response2.status_code == 200 and response2.json()["status"] == "paused"
    paused = [e for e in host2.events["r1"] if e["type"] == contracts.RUN_PAUSED][-1]
    assert paused["payload_json"]["reason_code"] == "host_error"
    assert paused["payload_json"]["callback"] == "admit"
    assert host2.steps["a1"]["status"] == "pending"


def test_a_lost_action_outcome_pauses_over_the_wire_and_is_never_re_dispatched():
    host = _objective_host()
    host.decisions = [
        {
            "kind": "act",
            "decision_id": "d1",
            "actions": [_action("a1", "write_file", {"path": "src/a.py", "content": "x"})],
        }
    ]
    host.behaviors["write_file"] = {"outcome": "teleported"}  # not an observable outcome
    first = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert first.status_code == 200 and first.json()["status"] == "paused"
    paused = [e for e in host.events["r1"] if e["type"] == contracts.RUN_PAUSED][-1]
    assert paused["payload_json"]["reason_code"] == "outcome_unknown"
    assert host.steps["a1"]["status"] == "running"
    invocations = sum(1 for _m, path in host.callback_log if path.endswith("/invoke"))
    assert invocations == 1
    host.runs["r1"]["status"] = "planned"
    second = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert second.json()["status"] == "paused"
    assert sum(1 for _m, path in host.callback_log if path.endswith("/invoke")) == invocations


def test_an_unknown_drive_mode_is_a_409_before_any_write():
    host = FakeHost()
    host.add_run("r1", drive_mode="telepathy")
    response = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert response.status_code == 409
    assert host.events["r1"] == []


def test_the_stream_shows_the_pause_when_a_decision_is_not_observed():
    host = _objective_host()
    host.decisions = [500]
    with _service(host).stream(
        "POST", "/agent/runs/r1/execute/stream", json=execution_body()
    ) as response:
        body = "".join(response.iter_text())
    assert response.status_code == 200
    assert "agent.run.paused" in body and "decision_unobserved" in body


def test_the_stream_ends_cleanly_when_the_host_lacks_protocol_2(caplog):
    host = FakeHost()
    host.add_run("r1", drive_mode="objective")
    with _service(host).stream(
        "POST", "/agent/runs/r1/execute/stream", json=execution_body()
    ) as response:
        body = "".join(response.iter_text())
    assert response.status_code == 200 and "data:" not in body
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
        ({"tokens": 0, "cost": 0}, (0, 0.0)),
    ],
)
def test_usage_is_parsed_strictly(answer, expected):
    host = _objective_host()
    host.usage_answer = answer
    remote, run = _remote(host)
    usage = remote.usage(run)
    assert (None if usage is None else (usage.tokens, usage.cost)) == expected


# Every report that is not a cumulative total, as JSON can carry it.
BAD_USAGE = [
    {"tokens": -1},
    {"tokens": True},
    {"tokens": 1.5},
    {"tokens": "5"},
    {"cost": -0.01},
    {"cost": "1"},
    {"cost": [1]},
    {"cost": False},
    {"tokens": 3, "cost": -1},
    # Integers JSON carries exactly but a float cannot hold: refused, never an OverflowError.
    {"cost": 10**400},
    {"cost": -(10**400)},
    {"tokens": 2**63},
]
# NaN and the infinities: Python's JSON decoder accepts them (NaN, Infinity, -Infinity).
NON_FINITE_USAGE = [{"cost": float("nan")}, {"cost": float("inf")}, {"cost": float("-inf")}]


class _UsageClient:
    """A host client whose usage answer is already decoded, non-finite numbers included."""

    def __init__(self, answer: dict[str, Any]) -> None:
        self.answer = answer

    def usage(self, run_id: str) -> dict[str, Any]:
        return self.answer


@pytest.mark.parametrize("answer", BAD_USAGE + NON_FINITE_USAGE)
def test_malformed_usage_is_a_protocol_error(answer):
    remote = RemoteObjectiveHost(_UsageClient(answer))  # type: ignore[arg-type]
    run = RunSnapshot.from_wire(_objective_host().runs["r1"])
    with pytest.raises(HostProtocolError, match="usage"):
        remote.usage(run)


@pytest.mark.parametrize("answer", BAD_USAGE)
def test_a_bad_usage_report_pauses_the_drive_with_a_host_error(answer):
    host = _objective_host()
    host.mandate_wire = Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=EffectLevel.L2,
        grants=frozenset({"code_write"}),
        scope=ResourceScope(file_globs=("src/**",)),
        budgets=Budgets(max_tokens=100, max_cost=1.0),
    ).to_wire()
    host.usage_answer = answer
    host.decisions = [{"kind": "finish", "decision_id": "d1"}]
    response = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert response.json()["status"] == "paused"
    paused = [e for e in host.events["r1"] if e["type"] == contracts.RUN_PAUSED][-1]
    assert paused["payload_json"]["reason_code"] == "host_error"
    assert paused["payload_json"]["callback"] == "usage"
    assert contracts.DECISION_MADE not in host.event_types("r1")


def test_large_but_representable_usage_still_reaches_its_budget():
    host = _objective_host()
    host.mandate_wire = Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=EffectLevel.L2,
        grants=frozenset({"code_write"}),
        scope=ResourceScope(file_globs=("src/**",)),
        budgets=Budgets(max_tokens=2**63 - 1, max_cost=1.0),
    ).to_wire()
    host.usage_answer = {"tokens": 2**63 - 1, "cost": 10**300}
    response = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert response.json()["status"] == "paused"
    paused = [e for e in host.events["r1"] if e["type"] == contracts.RUN_PAUSED][-1]
    assert paused["payload_json"]["reason_code"] == "budget_exhausted"
    assert paused["payload_json"]["limit"] == "tokens"
    remote = RemoteObjectiveHost(_UsageClient({"cost": 10**300}))  # type: ignore[arg-type]
    usage = remote.usage(RunSnapshot.from_wire(host.runs["r1"]))
    assert usage is not None and usage.cost == 1e300


def test_an_oversized_budget_cost_in_the_mandate_answer_is_a_protocol_error():
    wire = MANDATE.to_wire()
    wire["budgets"]["max_cost"] = 10**400
    host = _objective_host()
    host.mandate_wire = wire
    remote, run = _remote(host)
    with pytest.raises(HostProtocolError, match="max_cost"):
        remote.mandate(run)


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
    host.finish_answer = {"accepted": False, "deferred": True, "reason": "packaging first"}
    assert remote.verify_finish(run, decision).deferred is True
    for bad in ({"accepted": True, "deferred": True}, {"accepted": False, "deferred": "yes"}):
        host.finish_answer = bad
        with pytest.raises(HostProtocolError, match="deferred"):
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


def test_the_remote_decider_sends_what_the_engine_saw_and_reads_a_rationale():
    host = _objective_host()
    store, client = host.boundary()
    run = store.get_run("r1")
    assert run is not None
    decider = RemoteDecider(client, RunProfile("ollama", "llama3.2"))
    context = DecisionContext(
        run_id="r1",
        iteration=2,
        mandate_digest="m",
        observations=(Observation("a1", "model_call", "skipped", reason_code="grant_missing"),),
        available_actions=("write_file",),
        unavailable_actions=(("run_command", "not granted"),),
        mandate_summary="You act under a mandate.",
    )
    host.decisions = [{"kind": "finish", "decision_id": "d2", "rationale": "tests pass"}]
    assert decider.decide(run, context).rationale == "tests pass"
    sent = host.decide_bodies[-1]["context"]
    assert sent["observations"] == [
        {
            "action_id": "a1",
            "type": "model_call",
            "status": "skipped",
            "reason_code": "grant_missing",
        }
    ]
    assert sent["available_actions"] == ["write_file"]
    assert sent["unavailable_actions"] == [{"name": "run_command", "reason": "not granted"}]
    assert sent["mandate_summary"] == "You act under a mandate."


def test_step_snapshots_expose_their_output_references_and_error():
    host = _objective_host()
    host.add_step("r1", "a1", "model_call", output_refs_json={"observation": "o1"}, error="boom")
    store = HttpRunStore(HostClient(client=host.transport()))
    (step,) = store.get_steps("r1")
    assert step.output_refs == {"observation": "o1"} and step.error == "boom"
    host.steps["a1"]["output_refs_json"] = "not refs"
    host.steps["a1"]["error"] = 3
    (step,) = store.get_steps("r1")
    assert step.output_refs is None and step.error is None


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


@pytest.mark.parametrize(
    "outcome", ["failed", "success", "changed", "unknown", "stripped", "invalid"]
)
def test_objective_dependencies_over_http(outcome):
    host = _objective_host()
    actions = [
        _action(key, "write_file", {"path": f"src/{key}", "content": key})
        for key in ["evidence", "report", "other"]
    ]
    edges = [[], ["evidence"], []]
    for action, required in zip(actions, edges, strict=True):
        action["requires_v1"] = required
    if outcome == "stripped":
        del actions[1]["requires_v1"]
    if outcome == "invalid":
        edges[1].append("report")
    if outcome != "changed":
        actions[0]["verified_input_version_v1"] = "file@v1"
    host.decisions = [
        {"kind": "act", "decision_id": "d1", "actions": actions, "dependencies_v1": edges},
        {"kind": "finish", "decision_id": "d2"},
    ]
    replies = iter(
        [
            {"outcome": outcome, "error": "failed"}
            if outcome in ("failed", "unknown")
            else {"outcome": "completed"},
            {"outcome": "completed"},
            {"outcome": "completed"},
        ]
    )
    host.behaviors["write_file"] = lambda: next(replies)
    response = _service(host).post("/agent/runs/r1/execute", json=execution_body())
    assert response.status_code == 200
    calls = [path.split("/")[-2] for method, path in host.callback_log if path.endswith("/invoke")]
    assert any(h.get("x-slimx-agent-dependencies") == "1" for _, h in host.callback_requests)
    if outcome in ("stripped", "invalid"):
        assert not calls and response.json()["status"] == "paused"
    elif outcome == "unknown":
        assert calls == ["evidence"] and response.json()["status"] == "paused"
    elif outcome == "success":
        assert calls == ["evidence", "report", "other"]
    else:
        assert calls == ["evidence", "other"]
        assert host.steps["report"]["status"] == "skipped"
        assert host.event_types("r1").count(contracts.STEP_SKIPPED) == 1
        assert contracts.MANDATE_REFUSED not in host.event_types("r1")
        assert (
            host.decide_bodies[-1]["context"]["observations"][1]["reason_code"]
            == "prerequisite_unmet"
        )


def test_http_host_cannot_certify_missing_or_no_longer_settled_producer():
    from slimx_agent.http_store import StepSnapshot

    host = _objective_host()
    remote, run = _remote(host)
    producer = StepSnapshot.from_wire(_action("a", "run_command", {"argv": ["pytest"]}))
    assert remote.prerequisite_version(run, producer) is None
    host.add_step("r1", "a", "run_command", verified_input_version_v1="old")
    assert remote.prerequisite_version(run, producer) is None


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "missing",
        "swapped",
        "duplicate",
        "short_digests",
        "wrong_digest",
        "stripped_edge",
        "wrong_edge",
    ],
)
def test_http_lost_publication_ack_validates_every_row_before_admission(fault):
    from _fake_host import LossyClient

    host = _objective_host()
    actions = []
    edges = [[], ["evidence"], []]
    for key, required in zip(("evidence", "report", "other"), edges, strict=True):
        action = _action(key, "write_file", {"path": f"src/{key}", "content": key})
        action.update(requires_v1=required, verified_input_version_v1="file@v1")
        actions.append(action)
    host.decisions = [
        {"kind": "act", "decision_id": "d1", "actions": actions, "dependencies_v1": edges},
        {"kind": "finish", "decision_id": "d2"},
    ]
    lossy = LossyClient(host.transport(), method="POST", path_suffix="/events", nth=2)
    first = TestClient(create_app(host_client=HostClient(client=lossy)))
    path = "/agent/runs/r1/execute"
    interrupted = first.post(path, json=execution_body())
    assert interrupted.status_code == 502
    assert host.event_types("r1") == [contracts.DECISION_STARTED, contracts.DECISION_MADE]
    assert not host.admitted
    payload = host.events["r1"][-1]["payload_json"]
    order = host.step_order["r1"]
    if fault == "missing":
        order.pop(1)
    if fault == "swapped":
        order[:2] = reversed(order[:2])
    if fault == "duplicate":
        order.append("evidence")
    if fault == "short_digests":
        payload["action_digests"].pop()
    if fault == "wrong_digest":
        payload["action_digests"][2] = "wrong"
    if fault == "stripped_edge":
        host.steps["report"]["requires_v1"] = []
    if fault == "wrong_edge":
        payload["dependencies_v1"][2] = ["report"]
    resumed = _service(host).post(path, json=execution_body(2))
    assert resumed.status_code == 200, resumed.text
    calls = [url.split("/")[-2] for _, url in host.callback_log if url.endswith("/invoke")]
    if fault == "none":
        assert calls == ["evidence", "report", "other"] and resumed.json()["status"] == "completed"
    else:
        assert not calls and not host.admitted and len(host.decide_bodies) == 1
        assert not any(url.endswith("/finish") for _, url in host.callback_log)
        assert resumed.json()["status"] == "paused"
        assert host.events["r1"][-1]["payload_json"]["reason_code"] == "decider_failed"


@pytest.mark.parametrize("change", ["path", "edge", "grant", "mandate", "started"])
def test_http_admission_cannot_authorize_a_changed_detached_row(change):
    host = _objective_host()
    producer = _action("evidence", "write_file", {"path": "src/evidence", "content": "one"})
    producer.update(requires_v1=[], verified_input_version_v1="file@v1")
    consumer = _action("report", "write_file", {"path": "src/report", "content": "two"})
    if change == "grant":
        consumer = _action("report", "run_command", {"argv": ["pytest"]})
    consumer.update(requires_v1=["evidence"])
    host.decisions = [
        {
            "kind": "act",
            "decision_id": "d1",
            "actions": [producer, consumer],
            "dependencies_v1": [[], ["evidence"]],
        },
        {"kind": "finish", "decision_id": "d2"},
    ]

    class ChangeAfterReply:
        def __init__(self):
            self.inner = host.transport()

        def request(self, method, url, **kwargs):
            result = self.inner.request(method, url, **kwargs)
            if method == "POST" and url.endswith("/steps/report/admit"):
                if change == "path":
                    host.steps["report"]["arguments"]["path"] = "tests/report"
                if change == "edge":
                    host.steps["report"]["requires_v1"] = []
                if change == "grant":
                    host.runs["r1"]["allowed_tools_json"] = []
                if change == "mandate":
                    host.mandate_wire = {**host.mandate_wire, "auto_level": None}
            if (
                method == "POST"
                and url.endswith("/steps/report/state")
                and change == "started"
                and host.steps["report"]["status"] == "running"
            ):
                host.steps["report"]["arguments"]["path"] = "tests/report"
            return result

    service = TestClient(create_app(host_client=HostClient(client=ChangeAfterReply())))
    result = service.post("/agent/runs/r1/execute", json=execution_body())
    assert result.status_code == 200, result.text
    sent = [url.split("/")[-2] for method, url in host.callback_log if url.endswith("/invoke")]
    assert sent == ["evidence"] and result.json()["status"] == "paused"
    assert not host.retried and len(host.decide_bodies) == 1
