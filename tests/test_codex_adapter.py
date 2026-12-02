"""Offline SDK-typed Codex doubles. No harness, login, credential or provider is used."""

from __future__ import annotations

import os
import queue
import threading

import pytest

pytest.importorskip("openai_codex")

from openai_codex.client import CodexClient
from openai_codex.errors import TransportClosedError
from openai_codex.generated.notification_registry import NOTIFICATION_MODELS
from openai_codex.generated.v2_all import (
    GetAccountResponse,
    ThreadResumeResponse,
    ThreadStartResponse,
    TurnStartResponse,
)
from openai_codex.models import InitializeResponse, Notification, UnknownNotification

from slimx_agent import delegation as d
from slimx_agent.actions import EffectLevel
from slimx_agent.adapters import codex as c
from slimx_agent.mandate import Budgets, Mandate, ResourceScope


class FakeClient:
    def __init__(
        self, config, handler, *, script=(), status="completed", version=c.SUPPORTED_VERSION
    ):
        self.config, self.handler, self.script = config, handler, script
        self.status, self.version = status, version
        self.events = queue.Queue()
        self.requests = []
        self.closed = threading.Event()
        self.started = False
        self.actions = []
        self.thread = None
        self.overrides = {}
        self.account = {"type": "chatgpt", "email": "offline@example.invalid", "planType": "plus"}

    def start(self):
        self.started = True

    def initialize(self):
        return InitializeResponse(userAgent=f"codex/{self.version}")

    def account_read(self, params=None):
        return GetAccountResponse.model_validate(
            {"account": self.account, "requiresOpenaiAuth": True}
        )

    def _response(self, params, model):
        self.params = params
        cwd = self.config.cwd
        data = {
            "thread": {
                "id": "thread-1",
                "sessionId": "session-1",
                "cwd": cwd,
                "cliVersion": c.SUPPORTED_VERSION,
                "createdAt": 1,
                "updatedAt": 1,
                "preview": "",
                "ephemeral": False,
                "modelProvider": "openai",
                "source": "appServer",
                "status": {"type": "idle"},
                "turns": [],
            },
            "model": "offline-model",
            "modelProvider": "openai",
            "cwd": cwd,
            "approvalPolicy": "on-request",
            "approvalsReviewer": "user",
            "sandbox": {
                "type": "workspaceWrite",
                "writableRoots": [cwd],
                "networkAccess": False,
                "excludeTmpdirEnvVar": True,
                "excludeSlashTmp": True,
            },
            "serviceTier": None,
            "reasoningEffort": None,
            **self.overrides,
        }
        return model.model_validate(data)

    def thread_start(self, params):
        self.requests.append("start")
        return self._response(params, ThreadStartResponse)

    def thread_resume(self, thread_id, params):
        assert thread_id == "thread-1"
        self.requests.append("resume")
        return self._response(params, ThreadResumeResponse)

    def turn_start(self, thread_id, input_items, params=None):
        self.requests.append("turn")
        self.input, self.turn_params = input_items, params

        def play():
            try:
                self.emit(
                    "turn/started", {"turn": {"id": "turn-1", "status": "inProgress", "items": []}}
                )
                for step in self.script:
                    step(self)
                self.emit(
                    "turn/completed", {"turn": {"id": "turn-1", "status": self.status, "items": []}}
                )
            except BaseException as exc:  # noqa: BLE001 - surface scripted failures
                self.error = exc
                self.events.put(exc)

        self.thread = threading.Thread(target=play, daemon=True)
        self.thread.start()
        return TurnStartResponse.model_validate(
            {"turn": {"id": "turn-1", "status": "inProgress", "items": []}}
        )

    def emit(self, method, data):
        payload = {
            "threadId": "thread-1",
            "turnId": "turn-1",
            "completedAtMs": 1,
            "startedAtMs": 1,
            **data,
        }
        model = NOTIFICATION_MODELS.get(method)
        parsed = model.model_validate(payload) if model else UnknownNotification(payload)
        self.events.put(Notification(method, parsed))

    def next_turn_notification(self, turn_id):
        event = self.events.get(timeout=5)
        if isinstance(event, BaseException):
            raise event
        return event

    def turn_steer(self, thread_id, expected_turn_id, input_items):
        self.actions.append(("guidance", input_items))

    def turn_interrupt(self, thread_id, turn_id):
        self.actions.append(("interrupt", turn_id))
        self.closed.set()

    def close(self):
        self.closed.set()
        self.events.put(RuntimeError("closed"))

    def approve(self, method, **params):
        return self.handler(method, {"threadId": "thread-1", "turnId": "turn-1", **params})


@pytest.fixture
def setup(tmp_path):
    root, home, state = (tmp_path / name for name in ("workspace", "codex-home", "bindings"))
    for path in (root, home, state):
        path.mkdir(mode=0o700)
    clients = []

    def build(*, script=(), status="completed", version=c.SUPPORTED_VERSION, **overrides):
        def factory(config, handler):
            client = FakeClient(config, handler, script=script, status=status, version=version)
            client.overrides = overrides
            clients.append(client)
            return client

        return c.CodexAgent(codex_home=home, state_dir=state, client_factory=factory)

    return root, home, state, clients, build


def mandate(**kwargs):
    return Mandate(
        brief_digest="sha256:brief",
        actor="review",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(file_globs=("**",), destinations=("chatgpt.com",)),
        budgets=Budgets(max_actions=None),
        **kwargs,
    )


def run(setup, agent, **kwargs):
    root, *_ = setup
    request = kwargs.pop("request", d.DelegationRequest("Do the work", str(root)))
    return d.run_delegation(agent, request, mandate(), environ={"PATH": "/usr/bin:/bin"}, **kwargs)


def test_official_sdk_session(setup):
    def answer(client):
        client.emit(
            "item/completed", {"item": {"id": "answer-1", "type": "agentMessage", "text": "done"}}
        )

    outcome = run(setup, setup[-1](script=[answer]))
    assert outcome.result.status == d.COMPLETED, outcome.result
    assert outcome.result.summary == "done"
    assert outcome.result.control == d.CONTROL_ESCALATIONS_ONLY
    assert outcome.result.resume_token
    assert outcome.result.usage == d.UNKNOWN_USAGE
    client = setup[3][0]
    assert client.params["approvalPolicy"] == "on-request"
    assert client.params["approvalsReviewer"] == "user"
    assert client.params["config"]["shell_environment_policy.inherit"] == "none"
    assert client.config.env["CODEX_HOME"] == str(setup[1])
    assert client.closed.is_set()


def answer(text):
    return lambda client: client.emit(
        "item/completed", {"item": {"id": "answer-1", "type": "agentMessage", "text": text}}
    )


def test_versions_and_cloud_authorization(setup, monkeypatch):
    with pytest.raises(d.DelegationError, match="destination"):
        d.run_delegation(
            setup[-1](),
            d.DelegationRequest("Do", str(setup[0])),
            Mandate("brief", "actor", EffectLevel.L2, frozenset(), ResourceScope()),
        )
    monkeypatch.setattr(c, "SDK_VERSION", "0.0.0")
    assert run(setup, setup[-1]()).result.status == d.FAILED
    assert not setup[3]
    monkeypatch.setattr(c, "SDK_VERSION", c.SUPPORTED_VERSION)
    assert run(setup, setup[-1](version="0.0.0")).result.status == d.FAILED
    assert setup[3][-1].requests == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"approvalPolicy": "never"},
        {"approvalsReviewer": "auto_review"},
        {"cwd": "/tmp"},
        {"modelProvider": "other"},
        {"sandbox": {"type": "dangerFullAccess"}},
        {
            "sandbox": {
                "type": "workspaceWrite",
                "writableRoots": ["/tmp"],
                "networkAccess": False,
                "excludeTmpdirEnvVar": True,
                "excludeSlashTmp": True,
            }
        },
        {
            "sandbox": {
                "type": "workspaceWrite",
                "writableRoots": [],
                "networkAccess": True,
                "excludeTmpdirEnvVar": True,
                "excludeSlashTmp": True,
            }
        },
        {
            "sandbox": {
                "type": "workspaceWrite",
                "writableRoots": [],
                "networkAccess": False,
                "excludeTmpdirEnvVar": False,
                "excludeSlashTmp": True,
            }
        },
        {
            "sandbox": {
                "type": "workspaceWrite",
                "writableRoots": [],
                "networkAccess": False,
                "excludeTmpdirEnvVar": True,
                "excludeSlashTmp": False,
            }
        },
    ],
)
def test_runtime_authority_widening_stops_before_turn(setup, overrides):
    outcome = run(setup, setup[-1](**overrides))
    assert outcome.result.status == d.FAILED
    assert setup[3][0].requests == ["start"]


@pytest.mark.parametrize(
    "params",
    [
        {"cwd": None},
        {"command": None},
        {"cwd": "/outside"},
        {"additionalPermissions": {"fileSystem": {"read": ["/etc"]}}},
        {"networkApprovalContext": {"host": "example.com"}},
        {"kind": "network"},
        {"environmentId": "external"},
    ],
)
def test_unsupported_escalations_are_refused(setup, params):
    replies = []

    def step(client):
        replies.append(
            client.approve(
                "item/commandExecution/requestApproval",
                **{"itemId": "exec-1", "command": "echo hi", "cwd": str(setup[0]), **params},
            )
        )

    result = run(setup, setup[-1](script=[step]), asker=lambda *_: d.ActionDecision.allow())
    assert result.result.status == d.COMPLETED
    assert replies == [{"decision": "decline"}]


def test_command_approval_and_evidence(setup):
    replies = []

    def step(client):
        replies.append(
            client.approve(
                "item/commandExecution/requestApproval",
                itemId="exec-1",
                approvalId="escalation-1",
                command="echo hi",
                cwd=str(setup[0]),
            )
        )
        client.emit(
            "item/completed",
            {
                "item": {
                    "id": "exec-1",
                    "type": "commandExecution",
                    "command": "echo hi",
                    "cwd": str(setup[0]),
                    "status": "completed",
                    "commandActions": [],
                    "exitCode": 0,
                    "processId": None,
                    "aggregatedOutput": "hi",
                    "durationMs": 1,
                }
            },
        )

    outcome = run(setup, setup[-1](script=[step]), asker=lambda *_: d.ActionDecision.allow())
    assert outcome.result.status == d.COMPLETED, getattr(setup[3][0], "error", outcome.result)
    assert replies == [{"decision": "accept"}]
    actions = [record.event for record in outcome.events if isinstance(record.event, d.ActionEvent)]
    assert len(actions) == 1 and actions[0].decided and actions[0].exit_code == 0


@pytest.mark.parametrize(
    "method, params",
    [
        ("item/permissions/requestApproval", {"itemId": "x"}),
        ("item/commandExecution/requestApproval", {"itemId": "x", "threadId": "other"}),
        ("item/commandExecution/requestApproval", {"itemId": "x", "turnId": "other"}),
        ("item/commandExecution/requestApproval", {}),
        ("item/tool/call", {"tool": "x", "callId": "x", "namespace": "other", "arguments": {}}),
    ],
)
def test_unknown_or_foreign_requests_fail_closed(setup, method, params):
    result = run(setup, setup[-1](script=[lambda client: client.approve(method, **params)]))
    assert result.result.status == d.FAILED


def test_dynamic_host_tool_and_replay(setup):
    seen, replies = [], []
    cap = d.HostCapability(
        "inspect",
        "Inspect host evidence",
        {"type": "object", "properties": {}, "additionalProperties": False},
        EffectLevel.L0,
    )

    def step(client):
        replies.append(
            client.approve("item/tool/call", tool="inspect", callId="call-1", arguments={})
        )
        client.approve("item/tool/call", tool="inspect", callId="call-1", arguments={})

    request = d.DelegationRequest("Do", str(setup[0]), capabilities=(cap,))
    result = run(
        setup,
        setup[-1](script=[step]),
        request=request,
        handlers={"inspect": lambda args: seen.append(args) or d.CapabilityResult("evidence")},
    )
    assert result.result.status == d.FAILED  # the duplicate is never dispatched
    assert seen == [{}]
    assert replies == [
        {"contentItems": [{"type": "inputText", "text": "evidence"}], "success": True}
    ]
    assert setup[3][0].params["dynamicTools"][0]["inputSchema"] == dict(cap.input_schema)


@pytest.mark.parametrize(
    "text, expected",
    [(' {"answer": "ok"}', d.COMPLETED), ('{"answer": 1}', d.FAILED), ("bad JSON", d.FAILED)],
)
def test_structured_answer_uses_schema(setup, text, expected):
    request = d.DelegationRequest(
        "Do",
        str(setup[0]),
        output_schema={
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        },
    )
    result = run(setup, setup[-1](script=[answer(text)]), request=request)
    assert result.result.status == expected
    if expected == d.COMPLETED:
        assert result.result.structured_output == {"answer": "ok"}


@pytest.mark.parametrize("status", ["failed", "interrupted"])
def test_partial_answer_is_retained(setup, status):
    result = run(setup, setup[-1](script=[answer("partial")], status=status))
    assert result.result.status == status and result.result.summary == "partial"


def test_resume_binding_and_reported_usage(setup):
    def usage(total):
        return lambda client: client.emit(
            "thread/tokenUsage/updated",
            {
                "tokenUsage": {
                    "total": {
                        "totalTokens": total,
                        "inputTokens": total,
                        "cachedInputTokens": 0,
                        "outputTokens": 0,
                        "reasoningOutputTokens": 0,
                    },
                    "last": {
                        "totalTokens": total,
                        "inputTokens": total,
                        "cachedInputTokens": 0,
                        "outputTokens": 0,
                        "reasoningOutputTokens": 0,
                    },
                    "modelContextWindow": None,
                }
            },
        )

    first = run(setup, setup[-1](script=[usage(10)]))
    assert first.result.usage.tokens == 10
    request = d.DelegationRequest("Continue", str(setup[0]), resume=first.result.resume_token)
    second = run(setup, setup[-1](script=[usage(15)]), request=request)
    assert second.result.usage.tokens == 5
    assert setup[3][-1].requests == ["resume", "turn"]
    assert "dynamicTools" not in setup[3][-1].params
    bad = d.DelegationRequest(
        "Continue", str(setup[0]), resume=first.result.resume_token, workspace_identity="different"
    )
    assert run(setup, setup[-1](), request=bad).result.status == d.FAILED


def test_auth_is_checked_by_sdk_without_reading_credentials(setup, monkeypatch):
    agent = setup[-1]()
    original = agent._factory

    def factory(config, handler):
        client = original(config, handler)
        client.account = None
        return client

    agent._factory = factory
    result = run(setup, agent)
    assert result.result.status == d.FAILED
    assert setup[3][0].requests == []
    assert c.CodexAgent(
        codex_home=setup[1], state_dir=setup[2], auth_mode="apiKey"
    ).capabilities.model_endpoints == ("https://api.openai.com/v1",)
    with pytest.raises(ValueError):
        c.CodexAgent(codex_home=setup[1], state_dir=setup[2], auth_mode="unknown")


@pytest.mark.parametrize(
    "name, contents",
    [
        ("config.toml", "mcp_servers = {}"),
        ("AGENTS.md", "ambient instructions"),
        ("hooks.json", "{}"),
        ("skills", "extension"),
        ("plugins", "extension"),
    ],
)
def test_ambient_configuration_is_refused_before_sdk_start(setup, name, contents):
    (setup[1] / name).write_text(contents)
    assert run(setup, setup[-1]()).result.status == d.FAILED
    assert not setup[3]


def test_workspace_configuration_and_unsafe_state_refused(setup):
    root, home, state, clients, build = setup
    (root / ".codex").mkdir()
    (root / ".codex" / "config.toml").write_text('model_provider = "other"')
    assert run(setup, build()).result.status == d.FAILED
    (root / ".codex" / "config.toml").unlink()
    home.chmod(0o755)
    assert run(setup, build()).result.status == d.FAILED
    home.chmod(0o700)
    link = state / "linked-home"
    link.symlink_to(home, target_is_directory=True)
    agent = build()
    agent.home = link
    assert run(setup, agent).result.status == d.FAILED
    agent.home = root
    assert run(setup, agent).result.status == d.FAILED
    assert not clients


def test_home_config_and_launcher_are_bounded(setup):
    root, home, state, _, _ = setup
    (home / "config.toml").write_text('model = "a-model"\n[notice]\nseen = true\n')
    c._prepared_home(home, root)
    script = c._launcher(state, {"PATH": "do not serialize", "SECRET": "do not serialize"})
    assert 'exec /usr/bin/env -i PATH="${PATH}" SECRET="${SECRET}"' in script.read_text()
    assert "do not serialize" not in script.read_text()
    with pytest.raises(d.DelegationError):
        c._launcher(state, {"bad-name": "value"})
    (home / "config.toml").write_text("x" * (c.MAX_RECORD + 1))
    with pytest.raises(d.DelegationError):
        c._prepared_home(home, root)


def test_resume_token_is_opaque_and_record_is_bounded(setup):
    root, _, state, clients, build = setup
    for token in ("../escape", "a" * 32):
        result = run(setup, build(), request=d.DelegationRequest("Do", str(root), resume=token))
        assert result.result.status == d.FAILED
    token = "b" * 32
    (state / (token + ".json")).write_text("x" * (c.MAX_RECORD + 1))
    result = run(setup, build(), request=d.DelegationRequest("Do", str(root), resume=token))
    assert result.result.status == d.FAILED and not clients


def test_guidance_interrupt_and_home_exclusion(setup):
    gate = threading.Event()

    def blocking(client):
        gate.set()
        assert client.closed.wait(2)

    agent = setup[-1](script=[blocking], status="interrupted")
    handle = d.start_delegation(agent, d.DelegationRequest("Do", str(setup[0])), mandate())
    assert gate.wait(2)
    # The same Codex home cannot be used by a second adapter session concurrently.
    assert run(setup, setup[-1]()).result.status == d.FAILED
    handle.send_guidance("Focus on tests")
    handle.interrupt()
    result = handle.wait()
    assert result and result.result.status == d.INTERRUPTED
    assert ("guidance", "Focus on tests") in setup[3][0].actions
    assert ("interrupt", "turn-1") in setup[3][0].actions


def test_close_unblocks_initialization(setup):
    entered = threading.Event()
    agent = setup[-1]()
    original = agent._factory

    def factory(config, handler):
        client = original(config, handler)

        def initialize():
            entered.set()
            assert client.closed.wait(2)
            raise RuntimeError("closed during initialize")

        client.initialize = initialize
        return client

    agent._factory = factory
    request = d.DelegationRequest(
        "Do", str(setup[0]), budget=d.DelegationBudget(max_wall_seconds=0.05)
    )
    handle = d.start_delegation(agent, request, mandate())
    assert entered.wait(2)
    result = handle.wait()
    assert result and result.result.status != d.COMPLETED
    assert setup[3][0].closed.is_set() and setup[3][0].requests == []


def test_event_scope_and_unknown_observation(setup):
    for payload in ({"threadId": "foreign"}, {"turnId": "foreign"}):
        outcome = run(
            setup,
            setup[-1](
                script=[lambda client, payload=payload: client.emit("item/unrecognized", payload)]
            ),
        )
        assert outcome.result.status == d.FAILED
    outcome = run(setup, setup[-1](script=[lambda client: client.emit("item/unrecognized", {})]))
    assert (
        outcome.result.status == d.COMPLETED
        and outcome.result.observation == d.OBSERVATION_FINAL_ONLY
    )


def test_file_approval_requires_evidence_and_never_grants_a_root(setup):
    seen = []

    def step(client):
        seen.append(client.approve("item/fileChange/requestApproval", itemId="file-1"))
        seen.append(
            client.approve(
                "item/fileChange/requestApproval", itemId="file-1", grantRoot=str(setup[0])
            )
        )

    result = run(setup, setup[-1](script=[step]), asker=lambda *_: d.ActionDecision.allow())
    assert result.result.status == d.COMPLETED
    assert seen == [{"decision": "decline"}, {"decision": "decline"}]


def test_item_and_call_bounds(setup, monkeypatch):
    monkeypatch.setattr(c, "MAX_ITEMS", 1)

    def step(client):
        for ident in ("one", "two"):
            client.emit(
                "item/completed", {"item": {"id": ident, "type": "agentMessage", "text": "hi"}}
            )

    assert run(setup, setup[-1](script=[step])).result.status == d.FAILED


def bare_session(setup, **request_values):
    agent = setup[-1]()
    request = d.DelegationRequest("Do", str(setup[0]), **request_values)
    events = []
    session = c.CodexSession(
        agent,
        request,
        lambda _: d.ActionDecision.allow(),
        events.append,
        lambda *_: d.CapabilityResult("ok"),
        {},
        setup[1],
        setup[2],
        {},
        None,
    )
    session._thread_id, session._turn_id = "thread-1", "turn-1"
    return session, events


def notice(method, **params):
    return Notification(
        method, UnknownNotification({"threadId": "thread-1", "turnId": "turn-1", **params})
    )


def test_file_move_checks_both_paths_and_updated_patch(setup):
    session, _ = bare_session(setup)
    policy = d.DelegatePolicy(mandate(), setup[0])
    session._decide = policy.decide
    changes = [
        {
            "path": str(setup[0] / "old"),
            "kind": {"type": "update", "move_path": "/outside"},
            "diff": "",
        }
    ]
    session._notice(notice("item/fileChange/patchUpdated", itemId="file-1", changes=changes))
    params = {"threadId": "thread-1", "turnId": "turn-1", "itemId": "file-1"}
    assert session._approval("item/fileChange/requestApproval", params) == {"decision": "decline"}
    changes[0]["kind"]["move_path"] = str(setup[0] / "new")
    session._notice(
        notice("item/started", item={"id": "file-1", "type": "fileChange", "changes": changes})
    )
    assert session._approval("item/fileChange/requestApproval", params) == {"decision": "accept"}
    del changes[0]["kind"]["move_path"]
    session._notice(
        notice("item/started", item={"id": "file-2", "type": "fileChange", "changes": changes})
    )
    assert session._approval("item/fileChange/requestApproval", {**params, "itemId": "file-2"}) == {
        "decision": "accept"
    }


def test_unknown_items_partial_updates_and_turn_fallback(setup):
    session, events = bare_session(setup)
    session._notice(notice("item/agentMessage/delta", delta="partial"))
    session._notice(notice("item/agentMessage/delta", delta=None))
    session._notice(notice("item/reasoning/textDelta", delta="ignored"))
    session._notice(notice("thread/status/changed"))
    for kind in ("reasoning", "userMessage", "plan", "contextCompaction", "futureTool"):
        session._notice(notice("item/completed", item={"id": kind, "type": kind}))
    session._notice(
        notice(
            "item/completed",
            item={
                "id": "comment",
                "type": "agentMessage",
                "phase": "commentary",
                "text": "not the answer",
            },
        )
    )
    turn = {
        "id": "turn-1",
        "status": "completed",
        "items": [{"id": "final", "type": "agentMessage", "text": "answer"}],
    }
    assert session._notice(notice("turn/completed", turn=turn)) == turn
    session._notice(notice("turn/completed", turn=turn))  # repeated items do not double count
    assert session._summary == "answer" and session._observation == d.OBSERVATION_FINAL_ONLY
    assert any(isinstance(event, d.ProgressEvent) and event.text == "partial" for event in events)
    with pytest.raises(d.DelegationError):
        session._notice(notice("turn/completed", turn={"id": "other"}))
    with pytest.raises(d.DelegationError):
        session._notice(notice("item/completed", item={}))


@pytest.mark.parametrize("total, baseline", [(None, 0), (-1, 0), (1, None), (1, 5)])
def test_unknown_usage_never_invents_zero(setup, total, baseline):
    session, _ = bare_session(setup)
    session._baseline = baseline
    session._notice(
        notice("thread/tokenUsage/updated", tokenUsage={"total": {"totalTokens": total}})
    )
    assert session._usage == d.UNKNOWN_USAGE


@pytest.mark.parametrize(
    "status, expected",
    [("failed", d.ACTION_FAILED), ("declined", d.ACTION_FAILED), ("inProgress", d.OUTCOME_UNKNOWN)],
)
def test_non_success_action_evidence(setup, status, expected):
    session, events = bare_session(setup)
    session._item({"id": "action", "type": "commandExecution", "status": status}, completed=True)
    assert events[-1].outcome == expected


def test_host_tool_refusal_failure_and_duplicate_completion(setup):
    session, events = bare_session(setup)
    session._decide = lambda _: d.ActionDecision.deny("denied")
    assert not session._tool({"tool": "inspect", "callId": "one", "arguments": {}})["success"]
    session._decide = lambda _: d.ActionDecision.allow()
    session._invoke = lambda *_: d.CapabilityResult("handler failed", True)
    assert not session._tool({"tool": "inspect", "callId": "two", "arguments": {}})["success"]
    session._item({"type": "dynamicToolCall", "id": "two", "status": "completed"}, completed=True)
    assert len(events) == 1 and events[0].outcome == d.ACTION_FAILED


def test_close_during_initialize_really_uses_sdk_close(setup):
    entered = threading.Event()
    agent = setup[-1]()
    original = agent._factory

    def factory(config, handler):
        client = original(config, handler)

        def initialize():
            entered.set()
            assert client.closed.wait(2)
            raise RuntimeError("initialization canceled")

        client.initialize = initialize
        return client

    agent._factory = factory
    events = []
    session = agent.start(
        d.DelegationRequest("Do", str(setup[0])),
        lambda _: d.ActionDecision.allow(),
        events.append,
        environment={},
        invoke=lambda *_: d.CapabilityResult(""),
    )
    assert entered.wait(1)
    session.send_guidance("early guidance")
    session.close()
    assert session.wait(1) is not None
    assert setup[3][0].closed.is_set() and setup[3][0].requests == []
    assert any(isinstance(event, d.GuidanceEvent) and not event.delivered for event in events)
    with pytest.raises(d.GuidanceRefused):
        session.send_guidance("late")


def test_control_errors_are_evidence_not_unhandled_threads(setup):
    session, events = bare_session(setup)
    emitted = threading.Event()
    first = threading.Event()

    def emit(event):
        events.append(event)
        first.set()
        if len(events) == 4:
            session._done.set()
            emitted.set()

    session._emit = emit
    session.send_guidance("before client")
    session._commands.put(("interrupt", ""))
    session._controller.start()
    # First two requests run before a client exists, acknowledged by an explicit false event.
    assert first.wait(1)

    class Broken:
        def turn_steer(self, *args):
            raise RuntimeError("failure")

        def turn_interrupt(self, *args):
            raise RuntimeError("failure")

        def close(self):
            raise RuntimeError("failure")

    session._client = Broken()
    session._ready.set()
    session.send_guidance("message")
    session.interrupt()
    session.close()
    assert emitted.wait(1)
    session._controller.join(1)
    assert sum(isinstance(event, d.GuidanceEvent) for event in events) == 2


@pytest.mark.parametrize("stage", ["before", "start", "initialize", "thread_start", "turn_start"])
def test_interrupt_or_close_at_startup_boundaries(setup, stage):
    session, _ = bare_session(
        setup, variant="chosen-model", context=(d.ContextReference("evidence", "ref"),)
    )
    client = FakeClient(c.CodexConfig(cwd=str(setup[0])), session._approval)
    session._client = client
    if stage == "before":
        session._closing.set()
    elif stage == "start":
        client.start = session._closing.set
    elif stage == "initialize":
        original = client.initialize

        def initialize():
            session._interrupting.set()
            return original()

        client.initialize = initialize
    else:
        original = getattr(client, stage)

        def call(*args, **kwargs):
            session._interrupting.set()
            return original(*args, **kwargs)

        setattr(client, stage, call)
    result = session._drive(client)
    assert result.status == (d.COMPLETED if stage == "turn_start" else d.INTERRUPTED)
    if stage in ("thread_start", "turn_start"):
        assert client.params["model"] == "chosen-model"


def test_environment_overrides_and_symlinked_config_fail_before_start(setup):
    agent = setup[-1]()
    with pytest.raises(d.DelegationError, match="authentication"):
        agent.start(
            d.DelegationRequest("Do", str(setup[0])),
            lambda *_: None,
            lambda *_: None,
            environment={"OPENAI_API_KEY": "fake"},
            invoke=lambda *_: None,
        )
    (setup[1] / "config.toml").symlink_to(setup[2] / "missing")
    assert run(setup, agent).result.status == d.FAILED


def test_sdk_factory_never_uses_default_auto_approval(monkeypatch):
    captured = []
    monkeypatch.setattr(
        c, "CodexClient", lambda config, **kwargs: captured.append(kwargs) or object()
    )
    callback = lambda *_: {"decision": "decline"}
    c._client(c.CodexConfig(), callback)
    assert captured == [{"approval_handler": callback}]


def test_nonzero_command_exit_is_failed_and_unknown_cost_is_explicit(setup):
    session, events = bare_session(setup)
    session._item(
        {"id": "command", "type": "commandExecution", "status": "completed", "exitCode": 2},
        completed=True,
    )
    assert events[-1].outcome == d.ACTION_FAILED and events[-1].exit_code == 2
    request = d.DelegationRequest(
        "Do", str(setup[0]), budget=d.DelegationBudget(max_cost=1, max_tokens=50)
    )
    outcome = run(setup, setup[-1](), request=request)
    assert set(outcome.result.unenforced_budgets) == {"tokens", "cost"}


def test_sdk_model_conversion_does_not_log_raw_message_values(setup, recwarn):
    # The pinned SDK's model defaults include strings for enum fields. Pydantic's serializer
    # otherwise warns with the whole model value; emitting such a warning could expose text.
    client = FakeClient(c.CodexConfig(cwd=str(setup[0])), lambda *_: {})
    c._wire(client._response({}, ThreadStartResponse))
    assert not recwarn


def test_state_reads_refuse_fifo_and_symlink_without_blocking(setup):
    path = setup[2] / "record"
    os.mkfifo(path)
    with pytest.raises(d.DelegationError, match="ordinary"):
        c._read_bounded(path)
    path.unlink()
    path.symlink_to(setup[1])
    with pytest.raises(OSError):
        c._read_bounded(path)


def test_config_and_resume_reads_limit_actual_bytes(setup, monkeypatch):
    path = setup[2] / "record"
    path.write_bytes(b"abcde")
    monkeypatch.setattr(c, "MAX_RECORD", 4)
    with pytest.raises(d.DelegationError, match="bound"):
        c._read_bounded(path)
    path.write_bytes(b"abcd")
    assert c._read_bounded(path) == b"abcd"


def test_approval_callback_guidance_does_not_wait_on_sdk_reader(setup):
    start = threading.Event()
    ready = threading.Event()
    returned = threading.Event()
    steered = threading.Event()
    handle = None

    def script(client):
        assert start.wait(1)
        client.emit("item/agentMessage/delta", {"itemId": "progress-1", "delta": "ready"})
        assert ready.wait(1)
        client.approve(
            "item/commandExecution/requestApproval",
            itemId="command-1",
            command="echo hi",
            cwd=str(setup[0]),
        )
        returned.set()
        assert steered.wait(1)

    agent = setup[-1](script=[script])
    original = agent._factory

    def factory(config, handler):
        client = original(config, handler)

        def steer(*args):
            # A real SDK request needs its reader to return from approval first.
            assert returned.wait(1)
            steered.set()

        client.turn_steer = steer
        return client

    agent._factory = factory

    def on_event(record):
        if isinstance(record.event, d.ProgressEvent):
            ready.set()
        if isinstance(record.event, d.DecisionEvent):
            assert handle is not None
            handle.send_guidance("Focus on tests")

    handle = d.start_delegation(
        agent,
        d.DelegationRequest("Do", str(setup[0])),
        mandate(),
        asker=lambda *_: d.ActionDecision.allow(),
        on_event=on_event,
    )
    start.set()
    outcome = handle.wait()
    assert outcome.result.status == d.COMPLETED and steered.is_set(), getattr(
        setup[3][0], "error", outcome.result
    )


class MemorySdkTransport:
    """Use actual SDK requests, parser and reader/router; replace only process I/O.

    No Popen, CLI, authentication or network. Startup events intentionally precede the
    turn/start response, exercising the real SDK's pending-turn buffering.
    """

    def __init__(self, config, handler, *, complete=True):
        self.client = CodexClient(config, approval_handler=handler)
        self.messages = queue.Queue()
        self.writes = []
        self.rpc_waiting = threading.Event()
        self.terminated = threading.Event()
        fake = FakeClient(config, handler)
        transport = self

        class Process:
            stdin = None

            def terminate(self):
                transport.terminated.set()
                transport.messages.put(TransportClosedError("memory transport EOF"))

            def wait(self, timeout=None):
                return 0

            def kill(self):
                self.terminate()

        def start():
            self.client._proc = Process()
            self.client._reader_thread = threading.Thread(
                target=self.client._reader_loop, daemon=True
            )
            self.client._reader_thread.start()

        def read():
            message = self.messages.get(timeout=3)
            if isinstance(message, Exception):
                raise message
            return message

        def write(message):
            self.writes.append(message)
            method = message["method"]
            if method == "initialized":
                return
            if method in ("turn/steer", "turn/interrupt"):
                self.rpc_waiting.set()
                return  # deliberately unanswered until real SDK close produces transport EOF
            if method == "initialize":
                result = c._wire(fake.initialize())
            elif method == "account/read":
                result = c._wire(fake.account_read())
            elif method == "thread/start":
                result = c._wire(fake.thread_start(message["params"]))
            elif method == "turn/start":
                self.messages.put(
                    {
                        "method": "turn/started",
                        "params": {
                            "threadId": "thread-1",
                            "turn": {"id": "turn-1", "status": "inProgress", "items": []},
                        },
                    }
                )
                result = {"turn": {"id": "turn-1", "status": "inProgress", "items": []}}
            else:
                raise AssertionError(method)
            self.messages.put({"id": message["id"], "result": result})
            if method == "turn/start":
                self.messages.put(
                    {
                        "method": "item/completed",
                        "params": {
                            "threadId": "thread-1",
                            "turnId": "turn-1",
                            "completedAtMs": 1,
                            "item": {"id": "answer-1", "type": "agentMessage", "text": "partial"},
                        },
                    }
                )
                self.messages.put(
                    {
                        "method": "item/agentMessage/delta",
                        "params": {
                            "threadId": "thread-1",
                            "turnId": "turn-1",
                            "itemId": "progress-1",
                            "delta": "ready",
                        },
                    }
                )
                if complete:
                    self.messages.put(
                        {
                            "method": "turn/completed",
                            "params": {
                                "threadId": "thread-1",
                                "turn": {"id": "turn-1", "status": "completed", "items": []},
                            },
                        }
                    )

        self.client.start = start
        self.client._read_message = read
        self.client._write_message = write


def test_real_sdk_buffered_turn_started_and_complete_sequence(setup):
    transports = []
    agent = setup[-1]()

    def factory(config, handler):
        transport = MemorySdkTransport(config, handler)
        transports.append(transport)
        return transport.client

    agent._factory = factory
    outcome = run(setup, agent)
    assert outcome.result.status == d.COMPLETED and outcome.result.summary == "partial"
    assert transports[0].terminated.is_set()
    assert [message["method"] for message in transports[0].writes] == [
        "initialize",
        "initialized",
        "account/read",
        "thread/start",
        "turn/start",
    ]


@pytest.mark.parametrize("kind", ["guidance", "interrupt"])
def test_close_cancels_unanswered_real_sdk_rpc_and_releases_session(setup, kind):
    transports = []
    ready = threading.Event()
    agent = setup[-1]()

    def factory(config, handler):
        transport = MemorySdkTransport(config, handler, complete=False)
        transports.append(transport)
        return transport.client

    agent._factory = factory

    def event(record):
        if isinstance(record.event, d.ProgressEvent) and record.event.text == "ready":
            ready.set()

    handle = d.start_delegation(
        agent, d.DelegationRequest("Do", str(setup[0])), mandate(), on_event=event
    )
    assert ready.wait(1)
    if kind == "guidance":
        handle.send_guidance("Focus on tests")
    else:
        handle.interrupt()
    assert transports[0].rpc_waiting.wait(1)
    try:
        handle.close()
        assert transports[0].terminated.wait(1)
        outcome = handle.wait()
        assert outcome.result.status != d.COMPLETED and outcome.result.summary == "partial"
        assert not outcome.result.resume_token
        if kind == "guidance":
            assert any(
                isinstance(record.event, d.GuidanceEvent) and not record.event.delivered
                for record in outcome.events
            )
        # Driver and actual SDK reader/request waiters have finished; the home lease is released.
        transports[0].client._reader_thread.join(1)
        assert not transports[0].client._reader_thread.is_alive()
        assert run(setup, setup[-1]()).result.status == d.COMPLETED
    finally:
        transports[0].client._router.fail_all(TransportClosedError("test cleanup"))
        transports[0].client.close()


@pytest.mark.parametrize("status", ["completed", "interrupted", "failed"])
def test_started_action_without_completion_has_unknown_consumption(setup, status):
    def step(client):
        client.emit(
            "item/started",
            {
                "item": {
                    "id": "running",
                    "type": "commandExecution",
                    "command": "long-running command",
                    "cwd": str(setup[0]),
                    "status": "inProgress",
                    "commandActions": [],
                    "processId": "123",
                }
            },
        )

    outcome = run(setup, setup[-1](script=[step], status=status))
    assert outcome.result.observation == d.OBSERVATION_FINAL_ONLY
    assert outcome.result.consumed.actions is None
    assert any(
        isinstance(record.event, d.ProgressEvent) and "long-running command" in record.event.text
        for record in outcome.events
    )


def test_started_then_completed_action_retains_known_consumption(setup):
    def step(client):
        item = {
            "id": "running",
            "type": "commandExecution",
            "command": "command",
            "cwd": str(setup[0]),
            "status": "inProgress",
            "commandActions": [],
            "processId": "123",
        }
        client.emit("item/started", {"item": item})
        client.emit("item/completed", {"item": {**item, "status": "completed", "exitCode": 0}})

    outcome = run(setup, setup[-1](script=[step]))
    assert outcome.result.observation == d.OBSERVATION_PER_ACTION
    assert outcome.result.consumed.actions == 1


def test_queued_guidance_is_refused_before_terminal_settlement(setup, monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    real_start = threading.Thread.start

    def start(thread):
        if thread.name != "slimx-codex-control":
            real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", start)

    def step(client):
        entered.set()
        assert finish.wait(1)

    agent = setup[-1](script=[step])
    handle = d.start_delegation(agent, d.DelegationRequest("Do", str(setup[0])), mandate())
    assert entered.wait(1)
    handle.send_guidance("queued until completion")
    finish.set()
    outcome = handle.wait()
    guidance = [
        record.event for record in outcome.events if isinstance(record.event, d.GuidanceEvent)
    ]
    assert [event.delivered for event in guidance] == [True, False]
    assert "queued" in guidance[-1].reason
    refused = next(
        record.sequence
        for record in outcome.events
        if isinstance(record.event, d.GuidanceEvent) and not record.event.delivered
    )
    terminal = next(
        record.sequence for record in outcome.events if isinstance(record.event, d.FinishedEvent)
    )
    assert refused < terminal
    assert setup[3][0].actions == []


def test_plain_emit_admission_waits_for_its_recording_call(setup):
    session, _ = bare_session(setup)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    def emit(event):
        entered.set()
        assert release.wait(1)

    session._emit = emit
    session.send_guidance("in publication")
    _, ident = session._commands.get_nowait()
    publisher = threading.Thread(
        target=session._guidance_result, args=(ident, True, "acknowledged")
    )
    publisher.start()
    assert entered.wait(1)

    def finish():
        session._finish_guidance()
        finished.set()

    finisher = threading.Thread(target=finish)
    finisher.start()
    try:
        assert not finished.wait(0.05)
        assert not session._done.is_set()
        with pytest.raises(d.GuidanceRefused):
            session.send_guidance("too late")
    finally:
        release.set()
        publisher.join(1)
        finisher.join(1)
    assert finished.is_set()


@pytest.mark.parametrize("method", ["turn/started", "turn/completed"])
@pytest.mark.parametrize("thread_id, turn_id", [("foreign", "turn-1"), ("thread-1", "foreign")])
def test_real_sdk_turn_lifecycle_keeps_foreign_identity_refusal(setup, method, thread_id, turn_id):
    session, _ = bare_session(setup)
    client = CodexClient(approval_handler=session._approval)
    notification = client._coerce_notification(
        method,
        {
            "threadId": thread_id,
            "turn": {
                "id": turn_id,
                "status": "inProgress" if method == "turn/started" else "completed",
                "items": [],
            },
        },
    )
    with pytest.raises(d.DelegationError):
        session._notice(notification)


def test_pending_guidance_has_an_admission_bound_and_close_is_idempotent(setup, monkeypatch):
    session, events = bare_session(setup)
    monkeypatch.setattr(c, "MAX_ITEMS", 1)
    session.send_guidance("accepted")
    with pytest.raises(d.GuidanceRefused, match="too much"):
        session.send_guidance("refused")
    session.close()
    session.close()
    session._closer.join(1)
    session._finish_guidance()
    assert len(events) == 1 and not events[0].delivered


def test_result_settles_while_guidance_ack_callback_is_slow(setup):
    """Actual DelegationRun regression: recording must not wait for callback delivery."""
    entered, end_turn = threading.Event(), threading.Event()
    callback_entered, release_callback = threading.Event(), threading.Event()
    settled = threading.Event()
    outcomes = []

    def script(client):
        entered.set()
        assert end_turn.wait(2)

    def on_event(record):
        event = record.event
        if isinstance(event, d.GuidanceEvent) and event.reason == "Codex acknowledged guidance":
            callback_entered.set()
            assert release_callback.wait(2)

    handle = d.start_delegation(
        setup[-1](script=[script]),
        d.DelegationRequest("Do", str(setup[0])),
        mandate(),
        on_event=on_event,
    )
    assert entered.wait(1)
    handle.send_guidance("acknowledge this")
    assert callback_entered.wait(1)

    def wait():
        outcomes.append(handle.wait())
        settled.set()

    waiter = threading.Thread(target=wait, daemon=True)
    waiter.start()
    try:
        end_turn.set()
        assert settled.wait(1), "settlement waited for host callback delivery"
        assert outcomes[0].result.status == d.COMPLETED
        acknowledgements = [
            record.event
            for record in outcomes[0].events
            if isinstance(record.event, d.GuidanceEvent)
            and record.event.reason == "Codex acknowledged guidance"
        ]
        assert len(acknowledgements) == 1 and acknowledgements[0].delivered
    finally:
        release_callback.set()
        waiter.join(2)


def test_result_waits_for_recording_gap_but_records_guidance_only_once(setup):
    entered, end_turn = threading.Event(), threading.Event()
    recording, release_recording, settled = threading.Event(), threading.Event(), threading.Event()
    outcomes = []

    def script(client):
        entered.set()
        assert end_turn.wait(2)

    handle = d.start_delegation(
        setup[-1](script=[script]), d.DelegationRequest("Do", str(setup[0])), mandate()
    )
    assert entered.wait(1)
    emitter = setup[3][0].handler.__self__._emit
    original = emitter._record

    def record(event):
        if isinstance(event, d.GuidanceEvent) and event.reason == "Codex acknowledged guidance":
            recording.set()
            assert release_recording.wait(2)
        original(event)

    emitter._record = record
    handle.send_guidance("record exactly once")
    assert recording.wait(1)

    def wait():
        outcomes.append(handle.wait())
        settled.set()

    waiter = threading.Thread(target=wait, daemon=True)
    waiter.start()
    try:
        end_turn.set()
        assert not settled.wait(0.05), "settlement crossed the unrecorded guidance gap"
        release_recording.set()
        assert settled.wait(1)
        acknowledgements = [
            record.event
            for record in outcomes[0].events
            if isinstance(record.event, d.GuidanceEvent)
            and record.event.reason == "Codex acknowledged guidance"
        ]
        assert len(acknowledgements) == 1 and acknowledgements[0].delivered
    finally:
        release_recording.set()
        waiter.join(2)


def test_failed_initialization_never_marks_guidance_ready_during_cleanup(setup, monkeypatch):
    entered, fail_init = threading.Event(), threading.Event()
    cleanup_entered, release_cleanup = threading.Event(), threading.Event()
    guidance_processed = threading.Event()
    real_start = threading.Thread.start

    def start(thread):
        if thread.name != "slimx-codex-control":
            real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    agent = setup[-1]()
    factory = agent._factory

    def client_factory(config, handler):
        client = factory(config, handler)
        close = client.close

        def initialize():
            entered.set()
            assert fail_init.wait(2)
            raise RuntimeError("initialization failed before any turn")

        def held_close():
            cleanup_entered.set()
            assert release_cleanup.wait(2)
            close()

        client.initialize, client.close = initialize, held_close
        return client

    agent._factory = client_factory
    events = []

    def emit(event):
        events.append(event)
        if isinstance(event, d.GuidanceEvent):
            guidance_processed.set()

    session = agent.start(
        d.DelegationRequest("Do", str(setup[0])),
        lambda _: d.ActionDecision.allow(),
        emit,
        environment={},
        invoke=lambda *_: d.CapabilityResult(""),
    )
    try:
        assert entered.wait(1)
        session.send_guidance("queued before failed initialization")
        fail_init.set()
        assert cleanup_entered.wait(1)
        assert not session._finishing
        # Run the controller specifically between failed initialization and terminal
        # cleanup. No active turn exists, so it must refuse without invoking turn/steer.
        real_start(session._controller)
        assert guidance_processed.wait(1)
    finally:
        fail_init.set()
        release_cleanup.set()
        result = session.wait(2)
        if session._controller.ident is not None:
            session._controller.join(1)
    assert result is not None and result.status == d.FAILED
    assert not session._ready.is_set()
    assert setup[3][0].requests == []
    assert setup[3][0].actions == []
    assert [event.delivered for event in events if isinstance(event, d.GuidanceEvent)] == [False]
