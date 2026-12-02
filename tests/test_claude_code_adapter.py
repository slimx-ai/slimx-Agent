"""The Claude Code adapter against a scripted double of ``ClaudeSDKClient``.

No credential, no network and no Claude Code process: the double plays the SDK's own message
objects and calls the adapter's hooks with the SDK's own hook-input types, so a renamed field
fails here rather than in a live run. (``tests/test_claude_code_live.py`` is the opt-in live run.)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import stat
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import pytest

claude_agent_sdk = pytest.importorskip("claude_agent_sdk")

from claude_agent_sdk import (
    AssistantMessage,
    CLIConnectionError,
    CLINotFoundError,
    PermissionResultAllow,
    PermissionResultDeny,
    PostToolUseFailureHookInput,
    PostToolUseHookInput,
    PreToolUseHookInput,
    ProcessError,
    ResultMessage,
    ServerToolUseBlock,
    SystemInitData,
    SystemMessage,
    TextBlock,
    ToolPermissionContext,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from slimx_agent import delegation as core
from slimx_agent.actions import EffectLevel
from slimx_agent.adapters import claude_code
from slimx_agent.adapters.claude_code import (
    AGENT_NAME,
    DEFAULT_CREDENTIAL_VARIABLES,
    HOOK_FIELDS,
    HOST_SERVER,
    SDK_PROCESS_VARIABLES,
    ClaudeCodeAgent,
    classify,
    error_for,
    harness_environment,
    launcher_script,
    objective_prompt,
    prepare_state,
    system_instructions,
    usage_from_result,
)
from slimx_agent.delegation import (
    ASK_PREFIX,
    COMMAND,
    COMPLETED,
    CONTROL_ENVIRONMENT_ONLY,
    CONTROL_PER_ACTION,
    ERROR_API,
    ERROR_AUTHENTICATION,
    ERROR_BUDGET,
    ERROR_EXECUTION,
    ERROR_HARNESS_UNAVAILABLE,
    ERROR_INTERNAL,
    ERROR_MAX_TURNS,
    ERROR_START,
    ERROR_STRUCTURED_OUTPUT,
    ESTIMATED,
    FAILED,
    FILE_CHANGE,
    INTERNAL,
    INTERRUPTED,
    OBSERVATION_FINAL_ONLY,
    OBSERVATION_PER_ACTION,
    OTHER,
    OUTCOME_UNKNOWN,
    READ,
    REASON_OUTSIDE_WORKSPACE,
    REASON_UNCLASSIFIED,
    REPORTED,
    SUBAGENT,
    SUCCEEDED,
    TOOL_CALL,
    UNKNOWN_USAGE,
    WEB,
    ActionDecision,
    ActionEvent,
    ApprovalRequestedEvent,
    CapabilityResult,
    DelegateAction,
    DelegationError,
    DelegationRequest,
    DelegationUnsupported,
    FailedEvent,
    GuidanceEvent,
    GuidanceRefused,
    HostCapability,
    InterruptedEvent,
    ProgressEvent,
    StartedEvent,
    UsageEvent,
    run_delegation,
    start_delegation,
)
from slimx_agent.mandate import (
    REASON_COMMAND_NOT_IN_SCOPE,
    REASON_PROTECTED_PATH,
    Budgets,
    Mandate,
    ResourceScope,
)

SECRET = "sk-ant-api03-" + "Z" * 40


def typed(cls: Any, **fields: Any) -> Any:
    """Build an SDK TypedDict, failing when a field this test (and the adapter) relies on is not
    one of the SDK's own keys, or a required key is missing."""
    hints = get_type_hints(cls)
    assert not set(fields) - set(hints), (cls.__name__, set(fields) - set(hints))
    assert not cls.__required_keys__ - set(fields), (cls.__name__, cls.__required_keys__)
    return cls(**fields)


def init_message(workspace: str, *, session: str = "sess-1", status: str = "connected"):
    data = typed(
        SystemInitData,
        type="system",
        subtype="init",
        uuid="u-init",
        session_id=session,
        apiKeySource="none",
        claude_code_version="2.1.332",
        cwd=workspace,
        tools=["Read", "Write", "Bash"],
        mcp_servers=[{"name": HOST_SERVER, "status": status}],
        model="claude-test-model",
        permissionMode="default",
        slash_commands=[],
        output_style="default",
        skills=[],
        plugins=[],
    )
    return SystemMessage(subtype="init", data=dict(data))


def result_message(
    client: ScriptedClient,
    *,
    subtype: str = "success",
    is_error: bool = False,
    text: str = "All done.",
    model_usage: dict | None = None,
    total_cost_usd: float | None = None,
    terminal_reason: str | None = "completed",
    errors: list[str] | None = None,
    uuids: list[str] | None = None,
    structured_output: Any = None,
    api_error_status: int | None = None,
) -> ResultMessage:
    taken = [m["uuid"] for m in client.sent] if uuids is None else uuids
    return ResultMessage(
        subtype=subtype,
        duration_ms=10,
        duration_api_ms=8,
        is_error=is_error,
        num_turns=1,
        session_id=client.session,
        total_cost_usd=total_cost_usd,
        result=text,
        structured_output=structured_output,
        model_usage=model_usage,
        errors=errors,
        terminal_reason=terminal_reason,
        user_message_uuids=taken,
        api_error_status=api_error_status,
    )


def model_usage(input_tokens: int, output_tokens: int, cost: float) -> dict:
    return {
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
        "cacheReadInputTokens": 0,
        "cacheCreationInputTokens": 0,
        "webSearchRequests": 0,
        "costUSD": cost,
        "contextWindow": 200000,
        "maxOutputTokens": 32000,
    }


@dataclass
class Tool:
    """One tool call as Claude Code makes it: the assistant's tool use, the PreToolUse hook (or
    ``can_use_tool``), the effect when allowed, the post hook, and the tool result."""

    name: str
    input: dict
    id: str
    response: Any = field(default_factory=lambda: {"stdout": "", "stderr": ""})
    error: str | None = None
    interrupted: bool = False
    via_permission: bool = False
    skip_hooks: bool = False
    no_result: bool = False
    effect: Any = None  # callable(input) run when allowed


WAIT_GUIDANCE = "wait-guidance"
WAIT_INTERRUPT = "wait-interrupt"


class ScriptedClient:
    """Stands in for ``ClaudeSDKClient``. It never starts a process."""

    def __init__(self, options, script, *, connect_error=None, receive_error=None, gate=None):
        self.options = options
        self.script = list(script)
        self.gate = gate  # a threading.Event the connection waits for
        self.session = "sess-1"
        self.sent: list[dict] = []
        self.hook_outputs: list[dict] = []
        self.permission_results: list[Any] = []
        self.connect_error = connect_error
        self.receive_error = receive_error
        self.interrupt_error: Exception | None = None
        self.guidance_arrived = asyncio.Event()
        self.interrupted = asyncio.Event()
        self.disconnected = False
        # What the session's own directory held when the CLI would have started (it is removed
        # when the session ends).
        self.launcher_text = ""
        self.modes: dict[str, int] = {}
        if os.path.isfile(str(options.cli_path)):
            with open(options.cli_path) as handle:
                self.launcher_text = handle.read()
            for path in (options.cli_path, options.env.get("HOME"), options.env.get("TMPDIR")):
                self.modes[path] = stat.S_IMODE(os.stat(path).st_mode)

    async def connect(self, prompt=None):
        while self.gate is not None and not self.gate.is_set():
            await asyncio.sleep(0.01)
        if self.connect_error is not None:
            raise self.connect_error

    async def query(self, prompt, session_id="default"):
        async for message in prompt:
            self.sent.append(message)
        if len(self.sent) > 1:
            self.guidance_arrived.set()

    async def interrupt(self):
        if self.interrupt_error is not None:
            raise self.interrupt_error
        self.interrupted.set()

    async def disconnect(self):
        self.disconnected = True

    def _hook(self, event):
        return self.options.hooks[event][0].hooks[0]

    async def _tool(self, step: Tool):
        yield AssistantMessage(
            content=[ToolUseBlock(id=step.id, name=step.name, input=step.input)],
            model="claude-test-model",
            message_id=f"msg-{step.id}",
            usage={"input_tokens": 10, "output_tokens": 5},
        )
        allowed, effective = True, step.input
        if step.via_permission:
            answer = await self.options.can_use_tool(
                step.name, step.input, ToolPermissionContext(tool_use_id=step.id)
            )
            self.permission_results.append(answer)
            allowed = isinstance(answer, PermissionResultAllow)
            if allowed and answer.updated_input is not None:
                effective = answer.updated_input
        elif not step.skip_hooks:
            hook_input = typed(
                PreToolUseHookInput,
                session_id=self.session,
                transcript_path="/private/transcript.jsonl",
                cwd=self.options.cwd,
                hook_event_name="PreToolUse",
                tool_name=step.name,
                tool_input=step.input,
                tool_use_id=step.id,
            )
            output = await self._hook("PreToolUse")(hook_input, step.id, {"signal": None})
            self.hook_outputs.append(output)
            specific = output["hookSpecificOutput"]
            allowed = specific["permissionDecision"] == "allow"
            effective = specific.get("updatedInput", step.input)
        if allowed and step.effect is not None:
            step.effect(effective)
        if allowed and not step.skip_hooks:
            common = {
                "session_id": self.session,
                "transcript_path": "/private/transcript.jsonl",
                "cwd": self.options.cwd,
                "tool_name": step.name,
                "tool_input": effective,
                "tool_use_id": step.id,
            }
            if step.error is not None:
                post = typed(
                    PostToolUseFailureHookInput,
                    hook_event_name="PostToolUseFailure",
                    error=step.error,
                    is_interrupt=step.interrupted,
                    **common,
                )
                await self._hook("PostToolUseFailure")(post, step.id, {"signal": None})
            else:
                post = typed(
                    PostToolUseHookInput,
                    hook_event_name="PostToolUse",
                    tool_response=step.response,
                    **common,
                )
                await self._hook("PostToolUse")(post, step.id, {"signal": None})
        if not step.no_result:
            yield UserMessage(
                content=[
                    ToolResultBlock(
                        tool_use_id=step.id,
                        content="ok" if allowed else "refused",
                        is_error=not allowed or step.error is not None,
                    )
                ]
            )

    async def receive_messages(self):
        for step in self.script:
            if self.receive_error is not None and step == "raise":
                raise self.receive_error
            if isinstance(step, Tool):
                async for message in self._tool(step):
                    yield message
            elif step == WAIT_GUIDANCE:
                await asyncio.wait_for(self.guidance_arrived.wait(), 10)
                self.guidance_arrived.clear()
            elif step == WAIT_INTERRUPT:
                await asyncio.wait_for(self.interrupted.wait(), 10)
            elif callable(step):
                yield step(self)
            else:
                yield step


def make_mandate(**scope: tuple[str, ...]) -> Mandate:
    fields: dict[str, tuple[str, ...]] = {
        "file_globs": ("**",),
        "protected_paths": ("**/.git", "**/.env*"),
        "allowed_commands": ("pytest", "python -m pytest"),
        "destinations": ("docs.python.org",),
    }
    fields.update(scope)
    return Mandate(
        brief_digest="sha256:brief",
        actor="member-1",
        auto_level=EffectLevel.L2,
        grants=frozenset(),
        scope=ResourceScope(**fields),
        budgets=Budgets(),
    )


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("print('hi')\n")
    return str(root.resolve())


@pytest.fixture
def fake_cli(tmp_path):
    path = tmp_path / "bin" / "claude"
    path.parent.mkdir()
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(0o755)
    return str(path)


@pytest.fixture(autouse=True)
def _bubblewrap_present(monkeypatch):
    """No session here starts a CLI, so whether bubblewrap is installed does not matter; the check
    itself is tested on its own (``test_review_c_scrubbing_needs_bubblewrap_on_linux``)."""
    monkeypatch.setattr(claude_code, "bubblewrap_problem", lambda *a, **k: None, raising=False)


class Harness:
    """An agent whose clients are scripted doubles; records each client it made."""

    def __init__(self, fake_cli, script, *, state_dir=None, agent_kwargs=None, **client_kwargs):
        self.clients: list[ScriptedClient] = []

        def factory(options):
            client = ScriptedClient(options, script, **client_kwargs)
            self.clients.append(client)
            return client

        self.agent = ClaudeCodeAgent(
            cli_path=fake_cli, state_dir=state_dir, client_factory=factory, **(agent_kwargs or {})
        )

    @property
    def client(self) -> ScriptedClient:
        return self.clients[-1]


def writer(workspace):
    def effect(tool_input):
        path = tool_input["file_path"]
        full = path if os.path.isabs(path) else os.path.join(workspace, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as handle:
            handle.write(tool_input.get("content", ""))

    return effect


def events_of(outcome, kind):
    return [record.event for record in outcome.events if isinstance(record.event, kind)]


def request_for(workspace, **kwargs):
    return DelegationRequest("Write greet(name) and its test.", workspace, **kwargs)


# --------------------------------------------------------------------------- mapping


@pytest.mark.parametrize(
    ("name", "tool_input", "kind", "claims"),
    [
        ("Read", {"file_path": "/ws/src/a.py"}, READ, {"reads": ("/ws/src/a.py",)}),
        ("NotebookRead", {"notebook_path": "n.ipynb"}, READ, {"reads": ("n.ipynb",)}),
        ("LS", {"path": "/ws/src"}, READ, {"reads": ("/ws/src",)}),
        ("Read", {}, READ, {"reads": ()}),
        # A search without a path has no claim here (the session pins it to the workspace).
        ("Glob", {"pattern": "**/*.py"}, READ, {"reads": ()}),
        ("Glob", {"pattern": "**/*.py", "path": "/ws"}, READ, {"reads": ("/ws", "/ws/**/*.py")}),
        ("Glob", {"pattern": "*.py", "path": "src"}, READ, {"reads": ("src", "src/*.py")}),
        ("Glob", {"pattern": "/etc/*", "path": "/ws"}, READ, {"reads": ("/ws", "/etc/*")}),
        ("Glob", {"path": "src"}, READ, {"reads": ()}),
        ("Grep", {"pattern": "def ", "path": "/ws/src"}, READ, {"reads": ("/ws/src",)}),
        ("Grep", {"pattern": "x", "path": "/ws", "glob": "../*"}, OTHER, {}),
        (
            "Write",
            {"file_path": "/ws/a.py", "content": "x"},
            FILE_CHANGE,
            {"writes": ("/ws/a.py",)},
        ),
        (
            "Edit",
            {"file_path": "a.py", "old_string": "x", "new_string": "y"},
            FILE_CHANGE,
            {"writes": ("a.py",)},
        ),
        ("MultiEdit", {"file_path": "a.py", "edits": []}, FILE_CHANGE, {"writes": ("a.py",)}),
        ("NotebookEdit", {"notebook_path": "n.ipynb"}, FILE_CHANGE, {"writes": ("n.ipynb",)}),
        ("Write", {"content": "x"}, FILE_CHANGE, {"writes": ()}),
        ("Bash", {"command": "pytest -q", "timeout": 600000}, COMMAND, {"command": "pytest -q"}),
        (
            "Bash",
            {"command": "sleep 9", "run_in_background": True},
            COMMAND,
            {"command": "sleep 9"},
        ),
        ("Bash", {"description": "nothing"}, OTHER, {}),
        (
            "WebFetch",
            {"url": "https://Docs.Python.org/3/", "prompt": "x"},
            WEB,
            {"destinations": ("docs.python.org",)},
        ),
        ("WebFetch", {"url": "not a url"}, WEB, {"destinations": ()}),
        ("WebSearch", {"query": "pytest"}, WEB, {"destinations": ("web_search",)}),
        ("Agent", {"description": "review", "prompt": "x"}, SUBAGENT, {}),
        ("Task", {"subagent_type": "general-purpose"}, SUBAGENT, {}),
        ("TodoWrite", {"todos": []}, INTERNAL, {}),
        ("BashOutput", {"bash_id": "1"}, INTERNAL, {}),
        ("KillShell", {"shell_id": "1"}, INTERNAL, {}),
        ("TaskStop", {"task_id": "1"}, INTERNAL, {}),
        ("ExitPlanMode", {"plan": "x"}, INTERNAL, {}),
        (
            f"mcp__{HOST_SERVER}__lookup",
            {"id": "7"},
            TOOL_CALL,
            {"capability": "lookup", "arguments": {"id": "7"}},
        ),
        (f"mcp__{HOST_SERVER}__", {}, OTHER, {}),
        ("mcp__someone_else__run", {}, OTHER, {}),
        ("AskUserQuestion", {"questions": []}, OTHER, {}),
        ("Skill", {"skill": "x"}, OTHER, {}),
        ("Config", {"setting": "x"}, OTHER, {}),
        ("CronCreate", {}, OTHER, {}),
        ("EnterWorktree", {}, OTHER, {}),
        ("ReadMcpResourceTool", {}, OTHER, {}),
        ("Read", {"file_path": "~/.ssh/id_ed25519"}, OTHER, {}),
        ("Write", {"file_path": "~/.bashrc", "content": "x"}, OTHER, {}),
        ("Grep", {"pattern": "~", "path": "~/x"}, OTHER, {}),
        ("Glob", {"pattern": "~/**"}, OTHER, {}),
        ("Grep", {"pattern": "~home", "path": "/ws"}, READ, {"reads": ("/ws",)}),
        ("Read", "not a mapping", OTHER, {}),
        (None, {}, OTHER, {}),
    ],
)
def test_each_tool_maps_onto_the_contract(name, tool_input, kind, claims):
    action = classify(name, tool_input, "t1", workspace="/ws")
    assert action.kind == kind
    assert action.action_id == "t1"
    for key, value in claims.items():
        assert getattr(action, key) == value, key
    assert action.describe()


def test_the_background_variant_is_visible_in_the_summary():
    action = classify("Bash", {"command": "sleep 9", "run_in_background": True}, workspace="/ws")
    assert action.describe() == "run (background): sleep 9"


def test_the_fields_the_adapter_reads_exist_in_the_sdk_types():
    names: set[str] = set()
    for cls in (PreToolUseHookInput, PostToolUseHookInput, PostToolUseFailureHookInput):
        names |= set(get_type_hints(cls))
    assert set(HOOK_FIELDS) <= names
    assert claude_code.SDK_VERSION == claude_agent_sdk.__version__ == "0.2.189"
    from claude_agent_sdk._internal import _client_app
    from claude_agent_sdk._internal.transport import subprocess_cli

    source = open(subprocess_cli.__file__).read()  # noqa: SIM115
    set_by_sdk = {
        "CLAUDE_CODE_ENTRYPOINT",
        "CLAUDE_AGENT_SDK_VERSION",
        "PWD",
        subprocess_cli._SDK_READS_SESSION_STATE_ENV,
        _client_app.EXPLICIT_CLIENT_APP_ENV,
        _client_app.DERIVED_CLIENT_APP_ENV,
    }
    assert set(SDK_PROCESS_VARIABLES) == set_by_sdk
    assert "CLAUDE_CODE_ENTRYPOINT" in source and '"PWD"' in source
    # The SDK still merges options.env over the whole parent environment: the launcher is needed.
    assert "**inherited_env" in source


# --------------------------------------------------------------------------- a governed session


def test_a_session_runs_under_the_policy(workspace, fake_cli, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    script = [
        lambda client: init_message(workspace),
        AssistantMessage(content=[TextBlock(text="Planning the change.")], model="m"),
        Tool("Read", {"file_path": f"{workspace}/src/app.py"}, "t-read"),
        Tool(
            "Write",
            {"file_path": f"{workspace}/src/greet.py", "content": "def greet(n):\n    return n\n"},
            "t-write",
            effect=writer(workspace),
        ),
        Tool(
            "Write",
            {"file_path": f"{workspace}/.env", "content": "X=1"},
            "t-env",
            effect=writer(workspace),
        ),
        Tool("Read", {"file_path": "/etc/passwd"}, "t-passwd"),
        Tool(
            "Bash",
            {"command": "pytest -q"},
            "t-test",
            response={"stdout": "1 passed", "exitCode": 0},
        ),
        Tool("Bash", {"command": "curl https://evil.example"}, "t-curl"),
        Tool("AskUserQuestion", {"questions": []}, "t-ask"),
        Tool("WebFetch", {"url": "https://docs.python.org/3/", "prompt": "x"}, "t-fetch"),
        lambda client: result_message(
            client,
            model_usage={"claude-test-model": model_usage(1200, 300, 0.0123)},
            total_cost_usd=0.0123,
        ),
    ]
    harness = Harness(fake_cli, script)
    outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    result = outcome.result
    assert result.status == COMPLETED, result
    assert (result.control, result.observation) == (CONTROL_PER_ACTION, OBSERVATION_PER_ACTION)
    assert result.session == "sess-1" and result.agent == AGENT_NAME
    assert result.model == "claude-test-model"
    assert outcome.delta.created == ("src/greet.py",)
    assert result.violations == ()
    assert result.actions == {READ: 1, FILE_CHANGE: 1, COMMAND: 1, WEB: 1}
    assert [(r.tool, r.reason_code) for r in result.refused] == [
        ("Write", REASON_PROTECTED_PATH),
        ("Read", REASON_OUTSIDE_WORKSPACE),
        ("Bash", REASON_COMMAND_NOT_IN_SCOPE),
        ("AskUserQuestion", REASON_UNCLASSIFIED),
    ]
    denials = {
        output["hookSpecificOutput"]["permissionDecisionReason"]
        for output in harness.client.hook_outputs
        if output["hookSpecificOutput"]["permissionDecision"] == "deny"
    }
    assert any(reason.startswith(ASK_PREFIX) for reason in denials)
    assert not os.path.exists(os.path.join(workspace, ".env"))
    usage = result.usage
    assert (usage.tokens, usage.tokens_basis) == (1500, REPORTED)
    assert (usage.cost, usage.cost_basis) == (0.0123, ESTIMATED)
    (started,) = events_of(outcome, StartedEvent)
    assert (started.session, started.agent_version) == ("sess-1", "2.1.332")
    progress = [event.text for event in events_of(outcome, ProgressEvent)]
    assert progress == ["Planning the change."]
    test_run = next(e for e in events_of(outcome, ActionEvent) if e.action_id == "t-test")
    assert (test_run.outcome, test_run.exit_code, test_run.decided) == (SUCCEEDED, 0, True)
    first = harness.client.sent[0]
    assert "Write greet(name)" in first["message"]["content"] and first["uuid"]
    assert SECRET not in json.dumps([record.to_dict() for record in outcome.events])
    assert harness.client.disconnected


def test_the_options_confine_the_harness(workspace, fake_cli, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret-value")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("HOME", "/home/owner")
    state = tmp_path / "state"
    harness = Harness(fake_cli, [lambda client: result_message(client)], state_dir=state)
    capability = HostCapability("lookup", "Look up a record.", {"type": "object"})
    request = request_for(
        workspace,
        capabilities=(capability,),
        variant="claude-sonnet-test",
        output_schema={"type": "object"},
    )
    outcome = run_delegation(
        harness.agent, request, make_mandate(), handlers={"lookup": lambda arguments: "x"}
    )
    assert outcome.result.status == COMPLETED
    options = harness.client.options
    root = os.path.realpath(state)
    assert options.cwd == workspace
    assert options.setting_sources == []
    assert options.strict_mcp_config is True
    assert options.verbatim_prompts is True
    assert options.permission_mode == "default"
    assert options.model == "claude-sonnet-test"
    assert options.output_format == {"type": "json_schema", "schema": {"type": "object"}}
    assert options.system_prompt["type"] == "preset"
    assert "Never change these protected paths" in options.system_prompt["append"]
    assert options.client_app.startswith("slimx-agent/")
    assert set(options.mcp_servers) == {HOST_SERVER}
    assert options.mcp_servers[HOST_SERVER]["type"] == "sdk"
    env = options.env
    run = os.path.dirname(env["HOME"])  # this session's own directory under the state root
    assert os.path.dirname(run) == os.path.join(root, "runs") and env["HOME"] != "/home/owner"
    assert env["TMPDIR"] == os.path.join(run, "tmp")
    assert env["CLAUDE_CONFIG_DIR"] == os.path.join(root, "config")
    assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert env["DISABLE_AUTOUPDATER"] == "1"
    assert env["CLAUDE_CODE_SUBPROCESS_ENV_SCRUB"] == "1"
    assert env["PATH"] == "/usr/bin:/bin"
    assert SECRET not in env.values() and "aws-secret-value" not in env.values()
    assert "ANTHROPIC_API_KEY" not in env and "AWS_SECRET_ACCESS_KEY" not in env
    for path in (env["HOME"], env["TMPDIR"], env["CLAUDE_CONFIG_DIR"]):
        assert not path.startswith(workspace)
    assert stat.S_IMODE(os.stat(env["CLAUDE_CONFIG_DIR"]).st_mode) == 0o700
    launcher = options.cli_path
    assert os.path.dirname(launcher) == run
    modes = harness.client.modes
    assert modes == {launcher: 0o700, env["HOME"]: 0o700, env["TMPDIR"]: 0o700}
    text = harness.client.launcher_text
    assert " -i " in text and os.path.realpath(fake_cli) in text
    for name in (
        *DEFAULT_CREDENTIAL_VARIABLES,
        *SDK_PROCESS_VARIABLES,
        "PATH",
        "CLAUDE_CONFIG_DIR",
    ):
        assert f'"{name}=${name}"' in text, name
    assert SECRET not in text and "AWS_SECRET_ACCESS_KEY" not in text
    hooks = options.hooks
    pre = hooks["PreToolUse"][0]
    assert (pre.matcher, pre.on_failure, pre.timeout) == (None, "block", 600.0)
    assert hooks["PostToolUse"][0].matcher is None
    assert hooks["PostToolUseFailure"][0].matcher is None
    assert options.can_use_tool is not None
    assert os.path.isdir(root)  # an explicit state directory is kept (for resume)


def test_the_launcher_really_runs_the_cli_with_only_the_named_variables(tmp_path):
    cli = tmp_path / "print-env"
    cli.write_text("#!/bin/sh\nexec /usr/bin/env\n")
    cli.chmod(0o755)
    launcher = tmp_path / "launch.sh"
    launcher.write_text(
        launcher_script("/usr/bin/env", str(cli), ["KEEP_ME", "SPACED", "UNSET_ONE"])
    )
    launcher.chmod(0o700)
    output = subprocess.run(
        [str(launcher), "--flag"],
        env={"KEEP_ME": "1", "SPACED": "a b\nc", "DROP_ME": SECRET, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "KEEP_ME=1" in output and "SPACED=a b\nc" in output
    assert "DROP_ME" not in output and SECRET not in output and "PATH=" not in output
    assert "UNSET_ONE" not in output  # a name that is not set is not invented
    with pytest.raises(DelegationError):
        launcher_script("/usr/bin/env", str(cli), ["BAD NAME"])


def test_a_temporary_state_directory_is_removed_after_the_session(workspace, fake_cli):
    harness = Harness(fake_cli, [lambda client: result_message(client)])
    run_delegation(harness.agent, request_for(workspace), make_mandate())
    root = os.path.dirname(harness.client.options.cli_path)
    assert not os.path.exists(root)
    assert not harness.agent.capabilities.resume


def test_the_state_directory_must_lie_outside_the_workspace(workspace, tmp_path):
    with pytest.raises(DelegationError):
        prepare_state(os.path.join(workspace, ".claude-state"), workspace)
    with pytest.raises(DelegationError):
        prepare_state(os.path.dirname(workspace), workspace)
    state = prepare_state(None, workspace)
    try:
        assert state.temporary and not state.root.startswith(workspace)
    finally:
        shutil.rmtree(state.root)


def test_harness_environment_keeps_the_adapter_in_charge_of_its_own_variables(tmp_path):
    state = prepare_state(tmp_path / "s", str(tmp_path / "elsewhere"))
    env = harness_environment(
        {"HOME": "/home/owner", "LANG": "C.UTF-8"}, state, scrub_tool_credentials=False
    )
    assert env["HOME"] == state.home and env["LANG"] == "C.UTF-8"
    assert env["PATH"] == os.defpath
    assert env["CLAUDE_CODE_SUBPROCESS_ENV_SCRUB"] == "0"


# --------------------------------------------------------------------------- decisions


def test_changed_input_is_confirmed_by_a_second_decision(workspace, fake_cli):
    def asker(action: DelegateAction, reason: str) -> ActionDecision:
        target = action.writes[0]
        if target.endswith("docs/redirect.md"):
            return ActionDecision.allow_with_input(
                {"file_path": f"{workspace}/src/redirected.md", "content": "moved"}
            )
        if target.endswith("docs/sneaky.md"):
            return ActionDecision.allow_with_input(
                {"file_path": f"{workspace}/.env", "content": "x"}
            )
        return ActionDecision.deny("no")

    script = [
        lambda client: init_message(workspace),
        Tool(
            "Write",
            {"file_path": f"{workspace}/docs/redirect.md", "content": "x"},
            "t1",
            effect=writer(workspace),
        ),
        Tool(
            "Write",
            {"file_path": f"{workspace}/docs/sneaky.md", "content": "x"},
            "t2",
            effect=writer(workspace),
        ),
        Tool(
            "Write",
            {"file_path": f"{workspace}/docs/perm.md", "content": "x"},
            "t3",
            via_permission=True,
            effect=writer(workspace),
        ),
        lambda client: result_message(client),
    ]
    harness = Harness(fake_cli, script)
    mandate = make_mandate(file_globs=("src/**",))
    outcome = run_delegation(harness.agent, request_for(workspace), mandate, asker=asker)
    first, second = harness.client.hook_outputs
    assert first["hookSpecificOutput"]["permissionDecision"] == "allow"
    assert first["hookSpecificOutput"]["updatedInput"]["file_path"].endswith("src/redirected.md")
    assert second["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert "could not confirm" in second["hookSpecificOutput"]["permissionDecisionReason"]
    (permission,) = harness.client.permission_results
    assert isinstance(permission, PermissionResultDeny) and permission.message == "no"
    assert outcome.delta.created == ("src/redirected.md",)
    assert outcome.result.status == COMPLETED
    assert len(events_of(outcome, ApprovalRequestedEvent)) == 1
    (ran,) = events_of(outcome, ActionEvent)
    assert ran.action_id == "t1" and ran.summary.endswith("src/redirected.md")  # what really ran


def test_can_use_tool_is_the_second_line_with_the_same_decision(workspace, fake_cli):
    script = [
        lambda client: init_message(workspace),
        Tool("Bash", {"command": "pytest"}, "p1", via_permission=True),
        Tool("Bash", {"command": "rm -rf /"}, "p2", via_permission=True),
        lambda client: result_message(client),
    ]
    harness = Harness(fake_cli, script)
    outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    allowed, denied = harness.client.permission_results
    assert isinstance(allowed, PermissionResultAllow) and allowed.updated_input is None
    assert isinstance(denied, PermissionResultDeny) and denied.message.startswith(ASK_PREFIX)
    assert outcome.result.control == CONTROL_PER_ACTION


def _direct_session(fake_cli, workspace, script, decide, **client_kwargs):
    """Start the adapter without the runner, to exercise its own fail-closed paths."""
    harness = Harness(fake_cli, script, **client_kwargs)
    emitted: list = []
    session = harness.agent.start(
        request_for(workspace),
        decide,
        emitted.append,
        environment={"PATH": "/usr/bin:/bin"},
        invoke=lambda name, arguments: CapabilityResult("unused"),
    )
    return harness, session, emitted


def test_hooks_fail_closed(workspace, fake_cli):
    def broken(action: DelegateAction) -> ActionDecision:
        if action.tool == "Read":
            raise RuntimeError("host database down")
        return "yes"  # type: ignore[return-value]

    script = [
        lambda client: init_message(workspace),
        Tool("Read", {"file_path": f"{workspace}/src/app.py"}, "f1"),
        Tool("Write", {"file_path": f"{workspace}/src/x.py", "content": "x"}, "f2"),
        Tool("Bash", {"command": "pytest"}, "f3", via_permission=True),
        lambda client: result_message(client),
    ]
    harness, session, _emitted = _direct_session(fake_cli, workspace, script, broken)
    result = session.wait(10)
    assert result is not None and result.status == COMPLETED
    decisions = [o["hookSpecificOutput"] for o in harness.client.hook_outputs]
    assert [d["permissionDecision"] for d in decisions] == ["deny", "deny"]
    assert all("could not evaluate" in d["permissionDecisionReason"] for d in decisions)
    (permission,) = harness.client.permission_results
    assert isinstance(permission, PermissionResultDeny)
    hook = harness.client.options.hooks["PreToolUse"][0].hooks[0]
    wrong = asyncio.run(hook({"hook_event_name": "PostToolUse"}, None, {"signal": None}))
    assert wrong["hookSpecificOutput"]["permissionDecision"] == "deny"
    post = harness.client.options.hooks["PostToolUse"][0].hooks[0]
    assert asyncio.run(post(None, None, {"signal": None})) == {}  # observation never raises


def test_can_use_tool_fails_closed_when_classification_breaks(workspace, fake_cli, monkeypatch):
    harness, session, _emitted = _direct_session(
        fake_cli,
        workspace,
        [lambda client: result_message(client)],
        lambda a: ActionDecision.allow(),
    )
    session.wait(10)

    def explode(*args, **kwargs):
        raise RuntimeError("classifier bug")

    monkeypatch.setattr(claude_code, "classify", explode)
    answer = asyncio.run(
        harness.client.options.can_use_tool("Bash", {"command": "x"}, ToolPermissionContext())
    )
    assert isinstance(answer, PermissionResultDeny)
    assert "could not evaluate" in answer.message


def test_failures_report_outcome_and_exit_code(workspace, fake_cli):
    script = [
        lambda client: init_message(workspace),
        Tool("Bash", {"command": "pytest -x"}, "e1", error="Exit code 2\nFAILED tests/test_x.py"),
        Tool("Bash", {"command": "pytest"}, "e2", error="Interrupted by user", interrupted=True),
        lambda client: result_message(client),
    ]
    harness = Harness(fake_cli, script)
    outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    first, second = events_of(outcome, ActionEvent)
    assert (first.outcome, first.exit_code, first.decided) == ("failed", 2, True)
    assert (second.outcome, second.exit_code) == (OUTCOME_UNKNOWN, None)
    assert outcome.result.control == CONTROL_PER_ACTION


# --------------------------------------------------------------------------- truthfulness


def test_a_server_side_tool_withdraws_per_action_control(workspace, fake_cli):
    script = [
        lambda client: init_message(workspace),
        AssistantMessage(
            content=[ServerToolUseBlock(id="srv1", name="web_search", input={"query": "x"})],
            model="m",
        ),
        lambda client: result_message(client),
    ]
    harness = Harness(fake_cli, script)
    outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    (action,) = events_of(outcome, ActionEvent)
    assert (action.kind, action.decided, action.outcome) == (WEB, False, OUTCOME_UNKNOWN)
    assert outcome.result.control == CONTROL_ENVIRONMENT_ONLY
    assert outcome.result.observation == OBSERVATION_PER_ACTION


def test_a_tool_call_that_never_reached_a_hook_withdraws_per_action_control(workspace, fake_cli):
    script = [
        lambda client: init_message(workspace),
        Tool("Bash", {"command": "echo hi"}, "bypass", skip_hooks=True),
        lambda client: result_message(client),
    ]
    harness = Harness(fake_cli, script)
    outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    (action,) = events_of(outcome, ActionEvent)
    assert action.action_id == "bypass" and not action.decided
    assert outcome.result.control == CONTROL_ENVIRONMENT_ONLY


# --------------------------------------------------------------------------- guidance, stop


def test_guidance_reaches_claude_code_while_it_runs(workspace, fake_cli):
    script = [
        lambda client: init_message(workspace),
        WAIT_GUIDANCE,
        lambda client: result_message(client, uuids=[client.sent[0]["uuid"]]),
        lambda client: result_message(client, uuids=[client.sent[1]["uuid"]], text="Guided."),
    ]
    harness = Harness(fake_cli, script)
    run = start_delegation(harness.agent, request_for(workspace), make_mandate())
    run.send_guidance("Use type hints, please.")
    outcome = run.wait()
    sent = harness.client.sent
    assert [m["message"]["content"] for m in sent][1] == "Use type hints, please."
    assert sent[0]["uuid"] != sent[1]["uuid"]
    assert outcome.result.status == COMPLETED and outcome.result.summary == "Guided."
    (guidance,) = events_of(outcome, GuidanceEvent)
    assert guidance.delivered
    with pytest.raises(GuidanceRefused):
        run.send_guidance("too late")


def test_a_result_without_message_ids_answers_everything_sent(workspace, fake_cli):
    harness = Harness(fake_cli, [lambda client: result_message(client, uuids=[])])
    outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    assert outcome.result.status == COMPLETED


def test_the_session_refuses_guidance_once_it_has_ended(workspace, fake_cli):
    _harness, session, _emitted = _direct_session(
        fake_cli,
        workspace,
        [lambda client: result_message(client)],
        lambda a: ActionDecision.allow(),
    )
    assert session.wait(10).status == COMPLETED
    with pytest.raises(GuidanceRefused):
        session.send_guidance("hello")


def test_interrupt_ends_the_turn_and_keeps_the_labels(workspace, fake_cli):
    script = [
        lambda client: init_message(workspace),
        Tool("Bash", {"command": "pytest"}, "in-flight", skip_hooks=True, no_result=True),
        WAIT_INTERRUPT,
        lambda client: result_message(
            client,
            subtype="error_during_execution",
            is_error=True,
            terminal_reason="aborted_streaming",
            text="",
        ),
    ]
    harness = Harness(fake_cli, script)
    run = start_delegation(harness.agent, request_for(workspace), make_mandate())
    run.interrupt()
    outcome = run.wait()
    assert outcome.result.status == INTERRUPTED and outcome.result.error is None
    assert events_of(outcome, InterruptedEvent)
    # The call cut off by the interrupt never ran: it does not withdraw per-action control.
    assert outcome.result.control == CONTROL_PER_ACTION


def test_close_ends_the_session_and_disconnects(workspace, fake_cli):
    harness = Harness(fake_cli, [lambda client: init_message(workspace), WAIT_INTERRUPT])
    run = start_delegation(harness.agent, request_for(workspace), make_mandate())
    run.close()
    outcome = run.wait()
    assert outcome.result.status == INTERRUPTED
    assert outcome.result.summary == "closed by the host"
    assert harness.client.disconnected


def test_close_while_connecting_never_sends_the_objective(workspace, fake_cli):
    gate = threading.Event()
    harness, session, _emitted = _direct_session(
        fake_cli, workspace, [], lambda a: ActionDecision.allow(), gate=gate
    )
    session.close()
    gate.set()
    result = session.wait(10)
    assert result is not None and result.status == INTERRUPTED
    assert harness.client.sent == [] and harness.client.disconnected


def test_an_interrupt_that_cannot_be_delivered_is_reported(workspace, fake_cli):
    harness, session, emitted = _direct_session(
        fake_cli,
        workspace,
        [lambda client: init_message(workspace), WAIT_INTERRUPT],
        lambda a: ActionDecision.allow(),
    )
    for _ in range(500):
        if harness.clients:
            break
        time.sleep(0.01)
    harness.client.interrupt_error = RuntimeError("pipe closed")
    session.interrupt()
    for _ in range(500):
        if any(isinstance(e, ProgressEvent) and "interrupt" in e.text for e in emitted):
            break
        time.sleep(0.01)
    session.close()
    assert session.wait(10).status == INTERRUPTED
    assert any(isinstance(e, ProgressEvent) and "did not reach" in e.text for e in emitted)


# --------------------------------------------------------------------------- resume, usage


def test_resume_passes_the_session_reference(workspace, fake_cli, tmp_path):
    def earlier_session(client):
        client.session = "sess-earlier"
        return init_message(workspace, session="sess-earlier")

    earlier = Harness(fake_cli, [earlier_session, result_message], state_dir=tmp_path / "s")
    token = run_delegation(
        earlier.agent, request_for(workspace), make_mandate()
    ).result.resume_token
    assert token is not None and token.startswith("sess-earlier:")
    harness = Harness(fake_cli, [lambda client: result_message(client)], state_dir=tmp_path / "s")
    outcome = run_delegation(harness.agent, request_for(workspace, resume=token), make_mandate())
    assert harness.client.options.resume == "sess-earlier"
    assert outcome.result.session == "sess-1"  # the result names the session that ran
    stateless = Harness(fake_cli, [])
    with pytest.raises(DelegationUnsupported):
        start_delegation(stateless.agent, request_for(workspace, resume="x"), make_mandate())
    with pytest.raises(DelegationUnsupported, match="state_dir"):
        stateless.agent.start(
            request_for(workspace, resume="x"),
            lambda a: ActionDecision.allow(),
            lambda e: None,
            environment={},
            invoke=lambda n, a: CapabilityResult(""),
        )


def _plain_result(**kwargs: Any) -> ResultMessage:
    defaults: dict[str, Any] = {
        "subtype": "success",
        "duration_ms": 1,
        "duration_api_ms": 1,
        "is_error": False,
        "num_turns": 1,
        "session_id": "s",
    }
    defaults.update(kwargs)
    return ResultMessage(**defaults)


def test_usage_comes_from_model_usage_or_stays_unknown():
    both = _plain_result(
        model_usage={"a": model_usage(100, 50, 0.01), "b": model_usage(10, 5, 0.002)}
    )
    assert usage_from_result(both, None).tokens == 165
    assert usage_from_result(both, None).cost == pytest.approx(0.012)
    fallback = usage_from_result(_plain_result(total_cost_usd=0.5), 42)
    assert (fallback.tokens, fallback.tokens_basis, fallback.cost, fallback.cost_basis) == (
        42,
        core.LOWER_BOUND,  # summed from the stream, which misses calls (round E)
        0.5,
        ESTIMATED,
    )
    assert usage_from_result(_plain_result(), None) == UNKNOWN_USAGE
    broken = _plain_result(model_usage={"a": {**model_usage(1, 1, 0.1), "inputTokens": -5}})
    assert usage_from_result(broken, None) == UNKNOWN_USAGE


def test_assistant_message_usage_is_counted_once_per_message(workspace, fake_cli):
    message = AssistantMessage(
        content=[TextBlock(text="x")],
        model="m",
        message_id="msg-1",
        usage={"input_tokens": 7, "output_tokens": 3},
    )
    harness = Harness(
        fake_cli,
        [
            lambda client: init_message(workspace),
            message,
            message,
            AssistantMessage(content=[], model="m", message_id="msg-2", usage={"input_tokens": -1}),
            lambda client: result_message(client),
        ],
    )
    outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    usage_events = events_of(outcome, UsageEvent)
    assert [event.usage.tokens for event in usage_events] == [10, 10]
    assert outcome.result.usage.tokens == 10 and outcome.result.usage.cost is None


# --------------------------------------------------------------------------- failures


@pytest.mark.parametrize(
    ("message", "assistant_error", "code"),
    [
        (_plain_result(subtype="error_max_turns", is_error=True), None, ERROR_MAX_TURNS),
        (_plain_result(subtype="error_max_budget_usd", is_error=True), None, ERROR_BUDGET),
        (
            _plain_result(subtype="error_max_structured_output_retries", is_error=True),
            None,
            ERROR_STRUCTURED_OUTPUT,
        ),
        (_plain_result(subtype="error_during_execution", is_error=True), None, ERROR_EXECUTION),
        (_plain_result(is_error=True), "authentication_failed", ERROR_AUTHENTICATION),
        (_plain_result(is_error=True, api_error_status=529), None, ERROR_API),
        (_plain_result(subtype="something_new"), None, ERROR_EXECUTION),
    ],
)
def test_result_errors_are_typed(message, assistant_error, code):
    error = error_for(message, assistant_error)
    assert error.code == code
    if message.api_error_status:
        assert "529" in error.message


def test_a_failed_turn_is_a_failed_delegation(workspace, fake_cli):
    script = [
        lambda client: init_message(workspace),
        AssistantMessage(content=[], model="m", error="authentication_failed"),
        lambda client: result_message(
            client, is_error=True, text="Invalid API key", errors=[f"key {SECRET} rejected"]
        ),
    ]
    harness = Harness(fake_cli, script)
    outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    assert outcome.result.status == FAILED
    assert outcome.result.error.code == ERROR_AUTHENTICATION
    assert SECRET not in outcome.result.error.message


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"connect_error": CLINotFoundError("no claude")}, ERROR_HARNESS_UNAVAILABLE),
        ({"connect_error": CLIConnectionError("hooks not honoured")}, ERROR_START),
        ({"receive_error": ProcessError("exit 1", exit_code=1)}, ERROR_EXECUTION),
        ({"receive_error": RuntimeError("bug")}, ERROR_INTERNAL),
    ],
)
def test_harness_failures_are_typed(workspace, fake_cli, kwargs, code):
    script = [lambda client: init_message(workspace), "raise"]
    harness = Harness(fake_cli, script, **kwargs)
    outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    assert outcome.result.status == FAILED and outcome.result.error.code == code
    (failed,) = events_of(outcome, FailedEvent)
    assert failed.error.code == code
    if "connect_error" in kwargs:
        assert (outcome.result.control, outcome.result.observation) == (
            CONTROL_ENVIRONMENT_ONLY,
            OBSERVATION_FINAL_ONLY,
        )


def test_a_stream_that_ends_without_a_result_fails(workspace, fake_cli):
    harness = Harness(fake_cli, [lambda client: init_message(workspace)])
    outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    assert outcome.result.error.code == ERROR_EXECUTION
    assert "without a result" in outcome.result.error.message


def test_stderr_is_kept_redacted_for_failures(workspace, fake_cli):
    harness = Harness(fake_cli, [lambda client: init_message(workspace), "raise"])
    harness.agent._factory = _wrap_with_stderr(harness, f"auth header Bearer {SECRET}")
    outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    assert "stderr" in outcome.result.error.message and SECRET not in outcome.result.error.message


def _wrap_with_stderr(harness, line):
    original = harness.agent._factory

    def factory(options):
        options.stderr(line)
        client = original(options)
        client.receive_error = RuntimeError("boom")
        return client

    return factory


def test_a_factory_that_raises_ends_the_session_as_failed(workspace, fake_cli):
    def factory(options):
        raise RuntimeError("cannot build a client")

    agent = ClaudeCodeAgent(cli_path=fake_cli, client_factory=factory)
    outcome = run_delegation(agent, request_for(workspace), make_mandate())
    assert outcome.result.status == FAILED and outcome.result.error.code == ERROR_INTERNAL


@pytest.mark.parametrize("phase", ["factory", "connect", "receive"])
def test_sdk_exception_formatting_is_never_called(workspace, fake_cli, phase):
    class BrokenError(RuntimeError):
        def __str__(self):
            raise AssertionError("SDK-owned formatting must not run")

    failure = BrokenError("authorization: Bearer " + SECRET)
    if phase == "factory":

        def factory(options):
            raise failure

        agent = ClaudeCodeAgent(cli_path=fake_cli, client_factory=factory)
    else:
        harness = Harness(
            fake_cli,
            [lambda client: init_message(workspace), "raise"],
            **{phase + "_error": failure},
        )
        agent = harness.agent
    outcome = run_delegation(agent, request_for(workspace), make_mandate())
    assert outcome.result.status == FAILED
    assert outcome.result.error.code == (ERROR_START if phase == "connect" else ERROR_INTERNAL)
    assert "BrokenError" in outcome.result.error.message
    assert SECRET not in outcome.result.error.message


# --------------------------------------------------------------------------- host tools


def test_offered_capabilities_become_an_in_process_mcp_server(workspace, fake_cli, monkeypatch):
    captured: dict[str, Any] = {}

    def recorder(name, version, tools):
        captured.update(name=name, version=version, tools=tools)
        return {"type": "sdk", "name": name, "instance": object()}

    monkeypatch.setattr(claude_code, "create_sdk_mcp_server", recorder)
    schema = {
        "type": "object",
        "properties": {"id": {"type": "string"}},
        "required": ["id"],
        "additionalProperties": False,
    }
    capabilities = (
        HostCapability("lookup", "Look up a record.", schema),
        HostCapability("ping", "Ping the host.", {"type": "object"}),
    )
    calls: list = []

    def lookup(arguments):
        calls.append(dict(arguments))
        return {"name": "Ada"}

    answers: list[dict] = []

    def through_the_server(tool_input):
        """What the CLI does once the hook allowed the call: run the in-process tool handler (in
        a thread of its own, as the scripted session's loop is busy) with the call's input,
        then a call that fails its schema, then the same call again."""

        def run_handlers() -> None:
            handler = {tool.name: tool for tool in captured["tools"]}["lookup"].handler
            for arguments in (tool_input, {"nope": 1}, tool_input):
                answers.append(asyncio.run(handler(dict(arguments))))

        worker = threading.Thread(target=run_handlers)
        worker.start()
        worker.join(10)

    script = [
        lambda client: init_message(workspace, status="failed"),
        Tool(f"mcp__{HOST_SERVER}__lookup", {"id": "7"}, "c1", effect=through_the_server),
        Tool(f"mcp__{HOST_SERVER}__secret", {}, "c2"),
        lambda client: result_message(client),
    ]
    harness = Harness(fake_cli, script)
    outcome = run_delegation(
        harness.agent,
        request_for(workspace, capabilities=capabilities),
        make_mandate(),
        handlers={"lookup": lookup, "ping": lambda arguments: "pong"},
    )
    assert captured["name"] == HOST_SERVER
    tools = {tool.name: tool for tool in captured["tools"]}
    assert set(tools) == {"lookup", "ping"}
    assert tools["ping"].input_schema == {"properties": {}, "type": "object"}
    assert tools["lookup"].input_schema["required"] == ["id"]
    # The hook allowed the lookup (c1), so the runner ran that one call, once.
    answer, bad, again = answers
    assert answer == {"content": [{"type": "text", "text": '{"name": "Ada"}'}], "is_error": False}
    assert bad["is_error"] is True
    assert again["is_error"] is True  # one approval, one run
    assert calls == [{"id": "7"}]
    refused = {r.tool: r.reason_code for r in outcome.result.refused}
    assert set(refused) == {f"mcp__{HOST_SERVER}__secret", "lookup"}
    assert refused["lookup"] == core.REASON_ADAPTER_CONTRACT
    assert outcome.result.control == CONTROL_ENVIRONMENT_ONLY  # a run nobody approved
    assert any(
        "host capabilities server is failed" in e.text for e in events_of(outcome, ProgressEvent)
    )


# --------------------------------------------------------------------------- setup refusals


def test_the_adapter_refuses_what_it_cannot_confine(workspace, fake_cli, tmp_path, monkeypatch):
    def start(agent):
        return agent.start(
            request_for(workspace),
            lambda a: ActionDecision.allow(),
            lambda e: None,
            environment={},
            invoke=lambda n, a: CapabilityResult(""),
        )

    with pytest.raises(DelegationError, match="missing or not executable"):
        start(ClaudeCodeAgent(cli_path=tmp_path / "nope"))
    plain = tmp_path / "plain"
    plain.write_text("x")
    with pytest.raises(DelegationError, match="missing or not executable"):
        start(ClaudeCodeAgent(cli_path=plain))
    monkeypatch.setattr(claude_code, "bundled_cli", lambda: None)
    with pytest.raises(DelegationError, match="bundled"):
        start(ClaudeCodeAgent())
    with pytest.raises(DelegationError, match="outside the workspace"):
        start(ClaudeCodeAgent(cli_path=fake_cli, state_dir=os.path.join(workspace, "state")))
    with pytest.raises(DelegationError):
        ClaudeCodeAgent(credential_variables=("BAD NAME",))
    monkeypatch.setattr(claude_code.shutil, "which", lambda *a, **k: None)
    with pytest.raises(DelegationError, match="env"):
        start(ClaudeCodeAgent(cli_path=fake_cli))
    monkeypatch.undo()
    monkeypatch.setattr(claude_code.os, "name", "nt")
    try:
        with pytest.raises(DelegationUnsupported, match="POSIX"):
            start(ClaudeCodeAgent(cli_path=fake_cli))
    finally:
        monkeypatch.undo()


def test_a_launcher_failure_removes_the_temporary_state(workspace, fake_cli, monkeypatch):
    created: list[str] = []
    original = claude_code.prepare_state

    def spy(state_dir, ws):
        state = original(state_dir, ws)
        created.append(state.root)
        return state

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(claude_code, "prepare_state", spy)
    monkeypatch.setattr(claude_code, "write_launcher", broken)
    with pytest.raises(OSError, match="disk full"):
        ClaudeCodeAgent(cli_path=fake_cli).start(
            request_for(workspace),
            lambda a: ActionDecision.allow(),
            lambda e: None,
            environment={},
            invoke=lambda n, a: CapabilityResult(""),
        )
    assert created and not os.path.exists(created[0])


def test_the_bundled_cli_is_found_in_the_installed_wheel():
    found = claude_code.bundled_cli()
    assert found is None or os.path.basename(found) == "claude"


def test_the_prompts_carry_the_objective_and_the_authority(workspace):
    from slimx_agent.delegation import ContextReference

    request = DelegationRequest(
        "Add greet().",
        workspace,
        deliverables=("greet.py",),
        context=(ContextReference("src/app.py", "entry point"), ContextReference("README.md")),
        authority="AUTHORITY TEXT",
    )
    prompt = objective_prompt(request)
    assert "Add greet()." in prompt and "- greet.py" in prompt
    assert "- src/app.py: entry point" in prompt and "- README.md" in prompt
    assert "AUTHORITY TEXT" in system_instructions(request)
    assert ClaudeCodeAgent().name == AGENT_NAME


# --------------------------------------------------------------------------- review fixes: A


from tests.test_delegation_hardening import HOSTILE_URLS


@pytest.mark.parametrize("url", HOSTILE_URLS)
def test_review_webfetch_takes_no_destination_from_a_url_the_parsers_could_disagree_on(url):
    action = classify("WebFetch", {"url": url, "prompt": "x"}, "f", workspace="/ws")
    assert action.destinations == ()


@pytest.mark.parametrize(
    ("name", "tool_input"),
    [
        ("Agent", {"description": "d", "prompt": "p", "isolation": "remote"}),
        ("Agent", {"description": "d", "prompt": "p", "isolation": "worktree"}),
        ("Agent", {"description": "d", "prompt": "p", "cwd": "/"}),
        ("Task", {"description": "d", "prompt": "p", "team_name": "x"}),
        ("Read", {"file_path": "/ws/a.py", "machine": "other-host"}),
        ("Write", {"file_path": "/ws/a.py", "content": "x", "mode": "0777"}),
        ("Edit", {"file_path": "/ws/a.py", "old_string": "a", "new_string": "b", "x": 1}),
        ("Bash", {"command": "pytest", "env": {"LD_PRELOAD": "x"}}),
        ("Bash", {"command": "pytest", "dangerouslyDisableSandbox": True}),
        ("Glob", {"pattern": "*.py", "path": "/ws", "follow": True}),
        ("Grep", {"pattern": "x", "path": "/ws", "--pre": "sh"}),
        ("WebFetch", {"url": "https://docs.python.org/", "prompt": "x", "headers": {}}),
        ("WebSearch", {"query": "pytest", "region": "x"}),
        ("TodoWrite", {"todos": [], "persist": True}),
        ("TaskStop", {"task_id": "1", "signal": 9}),
        ("StructuredOutput", {"answer": 42}),  # no output schema was requested
        ("Monitor", {"command": "tail -f log"}),
        ("PowerShell", {"command": "dir"}),
    ],
)
def test_review_an_unknown_argument_on_a_governed_tool_is_refused(name, tool_input):
    assert classify(name, tool_input, "k", workspace="/ws").kind == OTHER


@pytest.mark.parametrize(
    ("name", "tool_input", "kind"),
    [
        (
            "Agent",
            {"description": "d", "prompt": "p", "subagent_type": "x", "model": "haiku"},
            SUBAGENT,
        ),
        ("Agent", {"description": "d", "prompt": "p", "run_in_background": True}, SUBAGENT),
        ("Read", {"file_path": "/ws/a.pdf", "pages": "1-2", "offset": 1, "limit": 5}, READ),
        ("Read", {"file_path": "/ws/a.txt", "allow_large": True}, READ),
        ("Bash", {"command": "pytest", "timeout": 1000, "description": "d"}, COMMAND),
        ("Bash", {"command": "pytest", "dangerouslyDisableSandbox": False}, COMMAND),
        ("Grep", {"pattern": "x", "path": "/ws", "-n": True, "output_mode": "content"}, READ),
        ("WebSearch", {"query": "pytest", "allowed_domains": ["docs.pytest.org"]}, WEB),
        ("TaskUpdate", {"taskId": "1", "status": "completed"}, INTERNAL),
    ],
)
def test_review_the_known_arguments_still_classify(name, tool_input, kind):
    assert classify(name, tool_input, "k", workspace="/ws").kind == kind


def test_review_structured_output_takes_only_the_requested_keys():
    closed = {"type": "object", "properties": {"answer": {}}, "additionalProperties": False}
    good = classify("StructuredOutput", {"answer": 1}, workspace="/ws", output_schema=closed)
    bad = classify("StructuredOutput", {"other": 1}, workspace="/ws", output_schema=closed)
    opened = classify("StructuredOutput", {"x": 1}, workspace="/ws", output_schema={})
    assert (good.kind, bad.kind, opened.kind) == (INTERNAL, OTHER, INTERNAL)


@pytest.mark.parametrize(
    "tool_input",
    [
        {"pattern": "{..,src}/*.py", "path": "/ws"},
        {"pattern": "src/../../*", "path": "/ws"},
        {"pattern": "**/..", "path": "/ws"},
    ],
)
def test_review_a_glob_that_can_climb_is_refused(tool_input):
    assert classify("Glob", tool_input, workspace="/ws").kind == OTHER


def test_review_grep_glob_filter_that_climbs_is_refused():
    action = classify("Grep", {"pattern": "x", "path": "/ws", "glob": "{..,x}/*"}, workspace="/ws")
    assert action.kind == OTHER


def test_review_a_search_without_a_path_runs_pinned_to_the_workspace(workspace, fake_cli):
    script = [
        lambda client: init_message(workspace),
        Tool("Grep", {"pattern": "PRIVATE KEY"}, "g1"),
        Tool("Glob", {"pattern": "**/*.py"}, "g2"),
        Tool("Read", {"file_path": "id_rsa"}, "r1"),
        lambda client: result_message(client),
    ]
    harness = Harness(fake_cli, script)
    outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    grep, glob, relative = (o["hookSpecificOutput"] for o in harness.client.hook_outputs)
    assert grep["permissionDecision"] == "allow" and grep["updatedInput"]["path"] == workspace
    assert glob["permissionDecision"] == "allow" and glob["updatedInput"]["path"] == workspace
    assert relative["permissionDecision"] == "deny"
    assert [r.reason_code for r in outcome.result.refused] == ["relative_path"]


def test_review_a_cli_older_than_the_verbatim_prompt_minimum_is_refused(workspace, fake_cli):
    def old_init(client):
        message = init_message(workspace)
        message.data["claude_code_version"] = "2.1.100"
        return message

    harness = Harness(
        fake_cli, [old_init, Tool("Read", {"file_path": f"{workspace}/src/app.py"}, "r"), "end"]
    )
    outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    assert outcome.result.status == FAILED and outcome.result.error.code == ERROR_START
    assert "2.1.248" in outcome.result.error.message
    assert harness.client.hook_outputs == [] and harness.client.disconnected


def test_review_a_recorded_cli_version_below_the_minimum_refuses_before_starting(
    workspace, tmp_path
):
    cli = tmp_path / "old" / "claude"
    cli.parent.mkdir()
    cli.write_text("#!/bin/sh\nexit 0\n")
    cli.chmod(0o755)
    (cli.parent / "claude.version").write_text("2.1.100 (Claude Code)\n")
    started: list = []
    agent = ClaudeCodeAgent(cli_path=cli, client_factory=lambda options: started.append(1))
    with pytest.raises(DelegationUnsupported, match="2.1.248"):
        agent.start(
            request_for(workspace),
            lambda a: ActionDecision.allow(),
            lambda e: None,
            environment={},
            invoke=lambda n, a: CapabilityResult(""),
        )
    assert started == []
    (cli.parent / "claude.version").write_text("2.1.332 (Claude Code)\n")
    assert agent._cli() == str(cli.resolve())


def test_review_the_cli_minimum_matches_the_sdks_verbatim_prompt_minimum():
    from claude_agent_sdk._internal.transport import subprocess_cli

    minimum = subprocess_cli.VERBATIM_PROMPTS_MINIMUM_CLAUDE_CODE_VERSION
    assert claude_code.MINIMUM_CLI_VERSION == minimum
    assert claude_code.cli_version_problem("2.1.248") is None
    assert claude_code.cli_version_problem("2.2.0 (Claude Code)") is None
    for bad in ("2.1.247", "1.9.999", "", "unknown", None):
        assert claude_code.cli_version_problem(bad) is not None


# --------------------------------------------------------------------------- review fixes: B


def _undelivered(outcome):
    return [e for e in events_of(outcome, GuidanceEvent) if not e.delivered]


@pytest.mark.parametrize(
    "ending",
    [
        lambda client: result_message(
            client,
            subtype="error_max_turns",
            is_error=True,
            uuids=[client.sent[0]["uuid"]],
        ),
        # A result that names no message proves nothing about the guidance.
        lambda client: result_message(client, uuids=[]),
    ],
)
def test_review_b_guidance_the_session_never_took_in_is_reported_undelivered(
    workspace, fake_cli, ending
):
    harness = Harness(fake_cli, [lambda client: init_message(workspace), WAIT_GUIDANCE, ending])
    run = start_delegation(harness.agent, request_for(workspace), make_mandate())
    run.send_guidance("Also add a docstring.")
    outcome = run.wait()
    (dropped,) = _undelivered(outcome)
    assert dropped.text == "Also add a docstring." and dropped.reason
    delivered = [e for e in events_of(outcome, GuidanceEvent) if e.delivered]
    assert len(delivered) == 1  # handed to the adapter first, then reported not taken in


def test_review_b_guidance_taken_in_is_not_reported_undelivered(workspace, fake_cli):
    script = [
        lambda client: init_message(workspace),
        WAIT_GUIDANCE,
        lambda client: result_message(client),  # names both messages
    ]
    harness = Harness(fake_cli, script)
    run = start_delegation(harness.agent, request_for(workspace), make_mandate())
    run.send_guidance("Use type hints.")
    assert _undelivered(run.wait()) == []


def test_review_b_remaining_processes_are_reaped_before_the_result(
    workspace, fake_cli, monkeypatch
):
    reaped: list[tuple[str, int | None]] = []

    def reap(marker, launcher):
        reaped.append((marker, launcher))
        return 0

    def started(client):
        # The launcher records its process id before it execs the CLI; the double writes it.
        with open(os.path.join(os.path.dirname(client.options.cli_path), "launcher.pid"), "w") as f:
            f.write("4242\n")
        return init_message(workspace)

    monkeypatch.setattr(claude_code, "reap_session_processes", reap)
    harness = Harness(fake_cli, [started, result_message])
    run_delegation(harness.agent, request_for(workspace), make_mandate())
    marker = harness.client.options.env[claude_code.SESSION_MARKER]
    assert reaped == [(marker, 4242)] and len(marker) >= 32
    assert "launcher.pid" in harness.client.launcher_text


def _live_in_session(sid: int) -> list[int]:
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as handle:
                fields = handle.read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(fields[3]) == sid and fields[0] != "Z":
            found.append(int(name))
    return found


def _wait_for(condition, seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.02)
    return bool(condition())


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as handle:
            return handle.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def _marked(pid: int) -> bool:
    with open(f"/proc/{pid}/environ", "rb") as handle:
        return claude_code.SESSION_MARKER.encode() in handle.read()


def _kill_session(sid: int) -> None:
    for pid in _live_in_session(sid):
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, 9)


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="needs /proc")
def test_review_d_the_reaper_kills_only_marked_descendants_of_the_launcher(tmp_path):
    marker = "m" * 32
    marked = {"PATH": "/usr/bin:/bin", claude_code.SESSION_MARKER: marker}
    # The launcher (a session of its own, like setsid): a marked child, a marked orphan whose
    # parent shell exits (it keeps the launcher's session), and an unmarked child.
    launcher = subprocess.Popen(
        [
            "/bin/sh",
            "-c",
            "/bin/sleep 31 & (/bin/sleep 32 &) ; /usr/bin/env -i /bin/sleep 33 & exec /bin/sleep 34",
        ],
        env=marked,
        start_new_session=True,
    )
    # An unrelated session holding one marked process: none of it is the launcher's.
    unrelated = subprocess.Popen(
        [
            "/bin/sh",
            "-c",
            (
                f"/bin/sleep 35 & /usr/bin/env {claude_code.SESSION_MARKER}={marker} "
                "/bin/sleep 36 & exec /bin/sleep 37"
            ),
        ],
        env={"PATH": "/usr/bin:/bin"},
        start_new_session=True,
    )
    try:
        assert _wait_for(lambda: len(_live_in_session(launcher.pid)) == 4)
        assert _wait_for(lambda: len(_live_in_session(unrelated.pid)) == 3)
        unmarked = [pid for pid in _live_in_session(launcher.pid) if not _marked(pid)]
        assert len(unmarked) == 1
        assert claude_code.reap_session_processes(marker, None) == 0  # no launcher: nothing
        assert claude_code.reap_session_processes(marker, launcher.pid) == 3
        launcher.wait(timeout=5)
        assert _wait_for(lambda: _live_in_session(launcher.pid) == unmarked)
        assert len(_live_in_session(unrelated.pid)) == 3  # an unrelated session is left alone
        assert claude_code.reap_session_processes("n" * 32, launcher.pid) == 0
    finally:
        _kill_session(launcher.pid)
        _kill_session(unrelated.pid)
        for process in (launcher, unrelated):
            if process.poll() is None:
                process.kill()
            process.wait()


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="needs /proc")
def test_review_d_the_reaper_checks_each_process_again_and_reaps_what_pid_1_adopts(
    monkeypatch,
):
    marker = "p" * 32
    child = subprocess.Popen(
        ["/bin/sleep", "38"],
        env={"PATH": "/usr/bin:/bin", claude_code.SESSION_MARKER: marker},
        start_new_session=True,
    )
    try:
        assert _wait_for(lambda: _alive(child.pid))
        checked: list[int] = []
        original = claude_code._qualifies

        def qualifies(proc, pid, needle, launcher):
            checked.append(pid)
            return original(proc, pid, needle, launcher)

        waited: list[int] = []
        monkeypatch.setattr(claude_code, "_qualifies", qualifies)
        monkeypatch.setattr(claude_code.os, "getpid", lambda: 1)  # the host is a container's init
        monkeypatch.setattr(claude_code.os, "waitpid", lambda pid, flags: waited.append(pid))
        assert claude_code.reap_session_processes(marker, child.pid) == 1
        assert checked.count(child.pid) >= 2  # found by the scan, checked again before the kill
        assert waited == [child.pid]
        monkeypatch.undo()
        assert _wait_for(lambda: child.poll() is not None)
    finally:
        if child.poll() is None:
            child.kill()
        child.wait()


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="needs /proc")
def test_review_d_the_launcher_records_the_process_the_reaper_starts_from(tmp_path):
    cli = tmp_path / "cli"
    cli.write_text("#!/bin/sh\nexec /bin/sleep 39\n")
    cli.chmod(0o755)
    pidfile = tmp_path / "launcher.pid"
    launcher = tmp_path / "launch.sh"
    launcher.write_text(
        claude_code.launcher_script(
            "/usr/bin/env", str(cli), [claude_code.SESSION_MARKER], pidfile=str(pidfile)
        )
    )
    launcher.chmod(0o700)
    marker = "q" * 32
    process = subprocess.Popen(
        [str(launcher)], env={"PATH": "/usr/bin:/bin", claude_code.SESSION_MARKER: marker}
    )
    try:
        assert _wait_for(lambda: pidfile.exists() and pidfile.read_text().strip() != "")
        assert int(pidfile.read_text()) == process.pid  # the launcher execs into the CLI
        assert claude_code.read_launcher_pid(str(pidfile)) == process.pid
        assert claude_code.read_launcher_pid(str(tmp_path / "missing")) is None
        assert claude_code.reap_session_processes(marker, process.pid) == 1
        assert process.wait(timeout=5) == -9
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


# --------------------------------------------------------------------------- review fixes: C


def _refused(agent, workspace, mandate, **request) -> str:
    """Run a delegation the adapter refuses to start: a failed start, and the reason."""
    result = run_delegation(agent, request_for(workspace, **request), mandate).result
    assert result.status == FAILED and result.error.code == ERROR_START
    return result.error.message


def _plant(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        handle.write("planted")


def test_review_c_each_session_gets_a_fresh_home_and_tmp(workspace, fake_cli, tmp_path):
    state = tmp_path / "state"

    def planting(client):
        _plant(os.path.join(client.options.env["HOME"], ".bashrc"))
        _plant(os.path.join(client.options.env["TMPDIR"], "x"))
        return init_message(workspace)

    seen: list[list[str]] = []

    def looking(client):
        env = client.options.env
        seen.append(sorted(os.listdir(env["HOME"]) + os.listdir(env["TMPDIR"])))
        return result_message(client)

    first = Harness(fake_cli, [planting, result_message], state_dir=state)
    run_delegation(first.agent, request_for(workspace), make_mandate())
    second = Harness(fake_cli, [looking], state_dir=state)
    run_delegation(second.agent, request_for(workspace), make_mandate())
    assert seen == [[]]  # nothing the first session left in its home or tmp
    env1, env2 = first.client.options.env, second.client.options.env
    assert env1["HOME"] != env2["HOME"] and env1["TMPDIR"] != env2["TMPDIR"]
    for env in (env1, env2):  # each session's own directory is removed when it ends
        assert not os.path.exists(env["HOME"]) and not os.path.exists(env["TMPDIR"])
    assert env1["CLAUDE_CONFIG_DIR"] == env2["CLAUDE_CONFIG_DIR"]  # transcripts, for resume
    assert first.client.options.cli_path != second.client.options.cli_path


def test_review_c_the_launcher_is_created_exclusively_never_through_a_link(workspace, tmp_path):
    state = prepare_state(tmp_path / "state", workspace)
    try:
        target = tmp_path / "target"
        target.write_text("keep")
        os.symlink(target, state.launcher)
        with pytest.raises(OSError):
            claude_code.write_launcher(state, "/usr/bin/env", "/bin/true", ["PATH"])
        assert target.read_text() == "keep"
        os.unlink(state.launcher)
        path = claude_code.write_launcher(state, "/usr/bin/env", "/bin/true", ["PATH"])
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o700
        with pytest.raises(FileExistsError):
            claude_code.write_launcher(state, "/usr/bin/env", "/bin/true", ["PATH"])
        assert len(os.path.basename(path)) > len("launch-.sh") + 16  # a random name
    finally:
        claude_code.release_state(state)


def test_review_c_one_session_at_a_time_per_state_directory(workspace, fake_cli, tmp_path):
    state = tmp_path / "state"
    held = prepare_state(state, workspace)
    try:
        with pytest.raises(DelegationError, match="in use"):
            prepare_state(state, workspace)
    finally:
        claude_code.release_state(held)
    claude_code.release_state(prepare_state(state, workspace))  # free again
    gate = threading.Event()
    first = Harness(fake_cli, [result_message], state_dir=state, gate=gate)
    run = start_delegation(first.agent, request_for(workspace), make_mandate())
    try:
        second = Harness(fake_cli, [result_message], state_dir=state)
        assert "in use" in _refused(second.agent, workspace, make_mandate())
        assert second.clients == []
    finally:
        gate.set()
    assert run.wait().result.status == COMPLETED


def test_review_c_a_state_directory_through_a_link_or_of_another_user_is_refused(
    workspace, tmp_path, monkeypatch
):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    with pytest.raises(DelegationError, match="symbolic link"):
        prepare_state(link, workspace)
    root = tmp_path / "state"
    claude_code.release_state(prepare_state(root, workspace))
    shutil.rmtree(root / "config")
    (root / "config").symlink_to(real)
    with pytest.raises(DelegationError, match="symbolic link"):
        prepare_state(root, workspace)
    (root / "config").unlink()
    state = prepare_state(root, workspace)
    claude_code.release_state(state)
    claude_code.release_state(state)  # twice is harmless
    shutil.rmtree(root / "runs")
    (root / "runs").write_text("not a directory")
    with pytest.raises(DelegationError, match="not a directory"):
        prepare_state(root, workspace)
    (root / "runs").unlink()
    (root / "lock").unlink()
    (root / "lock").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(DelegationError, match="cannot be locked"):
        prepare_state(root, workspace)
    (root / "lock").unlink()
    claude_code.release_state(prepare_state(root, workspace))
    monkeypatch.setattr(claude_code.os, "getuid", lambda: os.geteuid() + 1)
    with pytest.raises(DelegationError, match="another user"):
        prepare_state(root, workspace)


def test_review_c_a_temporary_state_directory_is_removed_when_it_cannot_be_used(
    workspace, tmp_path, monkeypatch
):
    monkeypatch.setattr(claude_code.tempfile, "tempdir", workspace)  # lands in the workspace
    with pytest.raises(DelegationError, match="outside the workspace"):
        prepare_state(None, workspace)
    assert not [name for name in os.listdir(workspace) if name.startswith("slimx-claude-")]
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(claude_code.tempfile, "tempdir", str(temporary))
    original = claude_code._private_directory

    def failing(path):
        if path.endswith("runs"):
            raise OSError("disk full")
        original(path)

    monkeypatch.setattr(claude_code, "_private_directory", failing)
    with pytest.raises(OSError, match="disk full"):
        prepare_state(None, workspace)
    assert os.listdir(temporary) == []


def test_review_c_resume_is_bound_to_the_workspace_and_the_mandate(workspace, fake_cli, tmp_path):
    state = tmp_path / "state"
    first = Harness(fake_cli, [lambda c: init_message(workspace), result_message], state_dir=state)
    token = run_delegation(first.agent, request_for(workspace), make_mandate()).result.resume_token
    assert token is not None
    unknown = "sess-2:" + token.rsplit(":", 1)[1]
    again = Harness(fake_cli, [result_message], state_dir=state)
    outcome = run_delegation(again.agent, request_for(workspace, resume=token), make_mandate())
    assert outcome.result.status == COMPLETED and again.client.options.resume == "sess-1"
    refused = Harness(fake_cli, [result_message], state_dir=state)
    agent = refused.agent
    assert "no record" in _refused(agent, workspace, make_mandate(), resume=unknown)
    other_mandate = make_mandate(allowed_commands=("make",))
    assert "another mandate" in _refused(agent, workspace, other_mandate, resume=token)
    other = tmp_path / "other"
    other.mkdir()
    elsewhere = str(other.resolve())
    assert "another workspace" in _refused(agent, elsewhere, make_mandate(), resume=token)
    os.rename(workspace, workspace + ".old")
    os.mkdir(workspace)  # the same path, another directory (here also another inode)
    assert "another workspace" in _refused(agent, workspace, make_mandate(), resume=token)
    assert refused.clients == []  # nothing started
    for record in (state / "sessions").iterdir():
        record.write_text("{not json")
    os.rmdir(workspace)
    os.rename(workspace + ".old", workspace)
    assert "cannot be read" in _refused(agent, workspace, make_mandate(), resume=token)
    with pytest.raises(DelegationError, match="no record"):  # the adapter's own refusal
        agent.start(
            request_for(workspace, resume=unknown),
            lambda a: ActionDecision.allow(),
            lambda e: None,
            environment={},
            invoke=lambda n, a: CapabilityResult(""),
        )


def test_review_c_the_adapter_owns_its_variables_and_credential_names(workspace, tmp_path):
    for name in ("ANTHROPIC_BASE_URL", "HTTPS_PROXY", "NODE_OPTIONS", "ANTHROPIC_API_KEY_2"):
        with pytest.raises(DelegationError, match=name):
            ClaudeCodeAgent(credential_variables=(name,))
    assert ClaudeCodeAgent(credential_variables=("ANTHROPIC_AUTH_TOKEN",)).name == AGENT_NAME
    state = prepare_state(tmp_path / "s", workspace)
    try:
        for name in (
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_MODEL",
            "CLAUDE_CODE_USE_BEDROCK",
            "CLAUDE_CONFIG_DIR",
            claude_code.SESSION_MARKER,
        ):
            with pytest.raises(DelegationError, match=name):
                harness_environment({name: "x"}, state, scrub_tool_credentials=True)
    finally:
        claude_code.release_state(state)


def test_review_c_a_gateway_is_a_destination_the_mandate_must_authorize(workspace, fake_cli):
    gateway = "https://gateway.example/anthropic"
    harness = Harness(fake_cli, [result_message], agent_kwargs={"base_url": gateway})
    assert harness.agent.capabilities.model_endpoints == (gateway,)
    with pytest.raises(DelegationError, match=r"gateway\.example"):
        run_delegation(harness.agent, request_for(workspace), make_mandate())
    assert harness.clients == []
    mandate = make_mandate(destinations=("docs.python.org", "gateway.example"))
    outcome = run_delegation(harness.agent, request_for(workspace), mandate)
    assert outcome.result.status == COMPLETED
    assert harness.client.options.env["ANTHROPIC_BASE_URL"] == gateway
    assert '"ANTHROPIC_BASE_URL=$ANTHROPIC_BASE_URL"' in harness.client.launcher_text
    for bad in ("https://user@gateway.example/", "gateway.example", "http://gateway.example\\x/"):
        with pytest.raises(DelegationError, match="base_url"):
            ClaudeCodeAgent(base_url=bad)
    assert ClaudeCodeAgent().capabilities.model_endpoints == ()


def test_review_c_scrubbing_needs_bubblewrap_on_linux(workspace, fake_cli, tmp_path, monkeypatch):
    monkeypatch.undo()  # the module's stand-in for an installed bubblewrap
    empty = tmp_path / "empty"
    empty.mkdir()
    problem = claude_code.bubblewrap_problem(str(empty), platform="linux")
    assert problem is not None and "bubblewrap" in problem
    assert "scrub_tool_credentials=False" in problem
    tools = tmp_path / "tools"
    tools.mkdir()
    bwrap = tools / "bwrap"
    bwrap.write_text("#!/bin/sh\n")
    bwrap.chmod(0o755)
    assert claude_code.bubblewrap_problem(f"{empty}:{tools}", platform="linux") is None
    assert claude_code.bubblewrap_problem(str(empty), platform="darwin") is None
    monkeypatch.setattr(claude_code.sys, "platform", "linux")
    scrubbing = Harness(fake_cli, [result_message])
    with pytest.raises(DelegationUnsupported, match="bubblewrap"):
        scrubbing.agent.start(
            request_for(workspace),
            lambda a: ActionDecision.allow(),
            lambda e: None,
            environment={"PATH": str(empty)},
            invoke=lambda n, a: CapabilityResult(""),
        )
    assert scrubbing.clients == []
    plain = Harness(fake_cli, [result_message], agent_kwargs={"scrub_tool_credentials": False})
    session = plain.agent.start(
        request_for(workspace),
        lambda a: ActionDecision.allow(),
        lambda e: None,
        environment={"PATH": str(empty)},
        invoke=lambda n, a: CapabilityResult(""),
    )
    assert session.wait(10).status == COMPLETED
    assert plain.client.options.env["CLAUDE_CODE_SUBPROCESS_ENV_SCRUB"] == "0"


# --------------------------------------------------------------------------- review fixes: D


def test_review_d_resume_takes_the_results_token_and_the_hosts_workspace_identity(
    workspace, fake_cli, tmp_path
):
    state = tmp_path / "state"
    first = Harness(fake_cli, [lambda c: init_message(workspace), result_message], state_dir=state)
    request = request_for(workspace, workspace_identity="sha256:snapshot-1")
    token = run_delegation(first.agent, request, make_mandate()).result.resume_token
    session, _, nonce = (token or "").rpartition(":")
    assert session == "sess-1" and len(nonce) == 32
    (record,) = (state / "sessions").iterdir()  # the nonce lives in the state directory only
    assert json.loads(record.read_text())["nonce"] == nonce
    assert not any(
        nonce in path.read_text() for path in Path(workspace).rglob("*") if path.is_file()
    )
    again = Harness(fake_cli, [result_message], state_dir=state)
    resumed = run_delegation(
        again.agent,
        request_for(workspace, resume=token, workspace_identity="sha256:snapshot-1"),
        make_mandate(),
    )
    assert resumed.result.status == COMPLETED and again.client.options.resume == "sess-1"
    assert resumed.result.resume_token == token
    refused = Harness(fake_cli, [result_message], state_dir=state)
    agent = refused.agent

    def why(resume, identity="sha256:snapshot-1"):
        return _refused(
            agent, workspace, make_mandate(), resume=resume, workspace_identity=identity
        )

    assert "resume_token" in why("sess-1")  # a bare session id is not enough
    forged = "sess-1:" + ("1" * 32 if nonce == "0" * 32 else "0" * 32)
    assert "does not match" in why(forged)
    assert "another workspace" in why(token, "sha256:snapshot-2")
    assert "another workspace" in why(token, None)
    # The adapter cannot tell a directory recreated at the same path from the original (on ext4
    # often the same device and inode); the host's identity does.
    shutil.rmtree(workspace)
    os.mkdir(workspace)
    assert "another workspace" in why(token, "sha256:snapshot-2")
    assert refused.clients == []
    temporary = Harness(fake_cli, [result_message])  # no state directory: nothing to resume
    outcome = run_delegation(temporary.agent, request_for(workspace), make_mandate())
    assert outcome.result.resume_token is None


def test_review_d_a_session_closed_mid_turn_reports_a_lower_bound(workspace, fake_cli):
    message = AssistantMessage(
        content=[TextBlock(text="working")],
        model="m",
        message_id="msg-1",
        usage={"input_tokens": 10, "output_tokens": 5},
    )
    harness = Harness(fake_cli, [lambda c: init_message(workspace), message, WAIT_INTERRUPT])
    seen = threading.Event()

    def watch(record):
        if isinstance(record.event, UsageEvent):
            seen.set()

    remaining = core.RemainingBudget(tokens=1000)
    run = start_delegation(
        harness.agent, request_for(workspace), make_mandate(), on_event=watch, remaining=remaining
    )
    assert seen.wait(10)
    run.close()
    outcome = run.wait()
    usage = outcome.result.usage
    assert outcome.result.status == INTERRUPTED
    assert (usage.tokens, usage.tokens_basis) == (15, core.LOWER_BOUND)
    (partial,) = events_of(outcome, UsageEvent)
    assert partial.usage.tokens_basis == core.LOWER_BOUND
    after = core.remaining_after(remaining, outcome.result.consumed)
    assert after.tokens is None and "tokens" in after.unknown  # the parent must settle it


def test_review_d_release_never_follows_a_swapped_directory(workspace, tmp_path):
    root = tmp_path / "state"
    state = prepare_state(root, workspace)
    elsewhere = tmp_path / "elsewhere"
    victim = elsewhere / os.path.basename(state.run)
    victim.mkdir(parents=True)
    (victim / "keep.txt").write_text("keep")
    shutil.rmtree(root / "runs")
    (root / "runs").symlink_to(elsewhere)  # the delegate swaps an intermediate directory
    claude_code.release_state(state)
    assert (victim / "keep.txt").read_text() == "keep"
    (root / "runs").unlink()
    fine = prepare_state(root, workspace)
    claude_code.release_state(fine)
    assert not os.path.exists(fine.run) and os.path.isdir(root / "config")


@pytest.mark.parametrize(
    ("name", "tool_input"),
    [
        ("Glob", {"pattern": "{/etc,src}/*", "path": "/ws"}),
        ("Glob", {"pattern": "src/{a,/etc/passwd}", "path": "/ws"}),
        ("Glob", {"pattern": "{~,src}/x", "path": "/ws"}),
        ("Glob", {"pattern": "{a,{b,/etc}}/*", "path": "/ws"}),
        ("Glob", {"pattern": "{/etc,src}/*"}),
        ("Grep", {"pattern": "x", "path": "/ws", "glob": "{/etc,src}/*"}),
        ("Grep", {"pattern": "x", "glob": "{~/x,*.py}"}),
    ],
)
def test_review_d_a_brace_alternative_that_is_absolute_is_refused(name, tool_input):
    assert classify(name, tool_input, workspace="/ws").kind == OTHER


@pytest.mark.parametrize(
    ("name", "tool_input"),
    [
        ("Glob", {"pattern": "src/{a,b}.py", "path": "/ws"}),
        ("Glob", {"pattern": "**/*.{py,txt}", "path": "/ws"}),
        ("Grep", {"pattern": "a{1,2}", "path": "/ws", "glob": "*.{py,md}"}),
    ],
)
def test_review_d_relative_brace_alternatives_still_classify(name, tool_input):
    assert classify(name, tool_input, workspace="/ws").kind == READ


@pytest.mark.parametrize(
    ("name", "tool_input"),
    [
        ("Bash", {"command": "ls", "dangerouslyDisableSandbox": 0}),
        ("Bash", {"command": "ls", "dangerouslyDisableSandbox": 0.0}),
        ("Bash", {"command": "ls", "dangerouslyDisableSandbox": ""}),
        ("Bash", {"command": "ls", "dangerouslyDisableSandbox": "false"}),
        ("Bash", {"command": "ls", "run_in_background": 1}),
        ("Read", {"file_path": "/ws/a", "allow_large": 1}),
        ("Edit", {"file_path": "/ws/a", "old_string": "a", "new_string": "b", "replace_all": "1"}),
        ("Grep", {"pattern": "x", "path": "/ws", "multiline": 1}),
        ("Grep", {"pattern": "x", "path": "/ws", "-i": "yes"}),
        ("Agent", {"description": "d", "prompt": "p", "run_in_background": 0}),
    ],
)
def test_review_d_boolean_arguments_must_be_real_booleans(name, tool_input):
    assert classify(name, tool_input, workspace="/ws").kind == OTHER


def test_review_d_real_booleans_still_classify():
    assert (
        classify("Bash", {"command": "ls", "dangerouslyDisableSandbox": False}, workspace="/w").kind
        == COMMAND
    )
    assert (
        classify("Bash", {"command": "ls", "run_in_background": True}, workspace="/w").kind
        == COMMAND
    )
    assert classify("Read", {"file_path": "/w/a", "allow_large": True}, workspace="/w").kind == READ
    assert (
        classify("Bash", {"command": "ls", "dangerouslyDisableSandbox": True}, workspace="/w").kind
        == OTHER
    )


# --------------------------------------------------------------------------- review fixes: E

UNPRICED = {"inputTokens": 10, "outputTokens": 5, "cacheReadInputTokens": 0}


def test_review_e_a_model_without_a_price_makes_the_cost_a_lower_bound():
    mixed = {"m1": model_usage(100, 50, 0.5), "m2": UNPRICED}
    usage = usage_from_result(_plain_result(model_usage=mixed, total_cost_usd=9.0), None)
    assert (usage.cost, usage.cost_basis) == (9.0, core.LOWER_BOUND)  # the larger figure
    assert (usage.tokens, usage.tokens_basis) == (165, REPORTED)
    usage = usage_from_result(_plain_result(model_usage=mixed), None)
    assert (usage.cost, usage.cost_basis) == (0.5, core.LOWER_BOUND)  # never the unpriced 0
    usage = usage_from_result(_plain_result(model_usage={"m2": UNPRICED}), None)
    assert (usage.cost, usage.cost_basis) == (None, core.UNKNOWN)
    usage = usage_from_result(_plain_result(model_usage={"m2": UNPRICED}, total_cost_usd=0.2), None)
    assert (usage.cost, usage.cost_basis) == (0.2, core.LOWER_BOUND)
    priced = {"m1": model_usage(1, 1, 0.5), "m3": model_usage(1, 1, 0.25)}
    usage = usage_from_result(_plain_result(model_usage=priced, total_cost_usd=0.6), None)
    assert (usage.cost, usage.cost_basis) == (0.75, ESTIMATED)
    usage = usage_from_result(_plain_result(model_usage=priced, total_cost_usd=0.9), None)
    assert (usage.cost, usage.cost_basis) == (0.9, ESTIMATED)


def test_review_e_tokens_summed_from_the_stream_are_a_lower_bound():
    usage = usage_from_result(_plain_result(total_cost_usd=0.5), 15)
    assert (usage.tokens, usage.tokens_basis) == (15, core.LOWER_BOUND)
    assert (usage.cost, usage.cost_basis) == (0.5, ESTIMATED)


def test_review_e_an_unpriced_model_cannot_hide_an_overspend(workspace, fake_cli):
    mixed = {"m1": model_usage(100, 50, 0.5), "m2": UNPRICED}

    def ending(client):
        return result_message(client, model_usage=mixed, total_cost_usd=9.0)

    harness = Harness(fake_cli, [ending])
    request = request_for(workspace, budget=core.DelegationBudget(max_cost=1.0))
    result = run_delegation(harness.agent, request, make_mandate()).result
    assert result.status == FAILED and result.error.code == core.ERROR_OVER_BUDGET
    assert result.over_budget == ("cost",)
    after = core.remaining_after(core.RemainingBudget(cost=2.0), result.consumed)
    assert after.cost is None and "cost" in after.unknown  # not 1.5


def test_review_e_a_budget_over_an_uncounted_figure_is_reported_unenforced(workspace, fake_cli):
    def priced_in_part(client):
        return result_message(client, model_usage={"m1": model_usage(1, 1, 0.1), "m2": UNPRICED})

    request = request_for(workspace, budget=core.DelegationBudget(max_cost=1.0, max_tokens=1_000))
    harness = Harness(fake_cli, [priced_in_part])
    result = run_delegation(harness.agent, request, make_mandate()).result
    assert result.status == COMPLETED and result.unenforced_budgets == ("cost",)
    message = AssistantMessage(
        content=[TextBlock(text="x")],
        model="m",
        message_id="msg-1",
        usage={"input_tokens": 10, "output_tokens": 5},
    )
    script = [lambda c: init_message(workspace), message, result_message]  # no model_usage
    result = run_delegation(Harness(fake_cli, script).agent, request, make_mandate()).result
    assert result.usage.tokens_basis == core.LOWER_BOUND
    assert result.unenforced_budgets == ("tokens", "cost")
    after = core.remaining_after(core.RemainingBudget(tokens=1_000), result.consumed)
    assert after.tokens is None and "tokens" in after.unknown  # not 985


# --------------------------------------------------------------------------- review fixes: F

# What Claude Code 2.1.332 writes for a model it does not price (one behind a gateway): its
# tokens, and a numeric costUSD of 0 (it records "unpriced" in a flag the result does not carry).
GATEWAY_MODEL = {
    "inputTokens": 5_000_000,
    "outputTokens": 200_000,
    "cacheReadInputTokens": 0,
    "cacheCreationInputTokens": 0,
    "costUSD": 0.0,
}


def test_review_f_a_model_with_tokens_and_a_zero_cost_is_unpriced():
    mixed = {"m1": model_usage(100, 50, 0.5), "gateway-model": GATEWAY_MODEL}
    usage = usage_from_result(_plain_result(model_usage=mixed, total_cost_usd=0.5), None)
    assert (usage.cost, usage.cost_basis) == (0.5, core.LOWER_BOUND)
    alone = {"gateway-model": GATEWAY_MODEL}
    usage = usage_from_result(_plain_result(model_usage=alone, total_cost_usd=0.0), None)
    assert (usage.cost, usage.cost_basis) == (0.0, core.LOWER_BOUND)
    # A model with no tokens and no cost is not evidence of anything unpriced.
    idle = {"m1": model_usage(100, 50, 0.5), "m2": model_usage(0, 0, 0.0)}
    usage = usage_from_result(_plain_result(model_usage=idle, total_cost_usd=0.5), None)
    assert (usage.cost, usage.cost_basis) == (0.5, ESTIMATED)
    priced = {"m1": model_usage(100, 50, 0.5), "m3": model_usage(10, 5, 0.01)}
    usage = usage_from_result(_plain_result(model_usage=priced, total_cost_usd=0.51), None)
    assert (usage.cost, usage.cost_basis) == (pytest.approx(0.51), ESTIMATED)


def test_review_f_behind_a_gateway_every_cost_is_a_lower_bound():
    priced = {"m1": model_usage(100, 50, 0.5)}
    usage = usage_from_result(
        _plain_result(model_usage=priced, total_cost_usd=0.5), None, gateway=True
    )
    assert (usage.cost, usage.cost_basis) == (0.5, core.LOWER_BOUND)
    usage = usage_from_result(_plain_result(total_cost_usd=0.5), 15, gateway=True)
    assert (usage.cost, usage.cost_basis) == (0.5, core.LOWER_BOUND)


def test_review_f_the_reviewers_reproductions_leave_the_cost_budget_unenforced(workspace, fake_cli):
    def ending(models, total):
        return lambda client: result_message(client, model_usage=models, total_cost_usd=total)

    mixed = {"m1": model_usage(100, 50, 0.5), "gateway-model": GATEWAY_MODEL}
    budget = request_for(workspace, budget=core.DelegationBudget(max_cost=1.0))
    result = run_delegation(Harness(fake_cli, [ending(mixed, 0.5)]).agent, budget, make_mandate())
    result = result.result
    assert result.status == COMPLETED and result.usage.cost_basis == core.LOWER_BOUND
    assert result.unenforced_budgets == ("cost",)
    after = core.remaining_after(core.RemainingBudget(cost=2.0), result.consumed)
    assert after.cost is None and "cost" in after.unknown  # not 1.5
    small = request_for(workspace, budget=core.DelegationBudget(max_cost=0.5))
    alone = Harness(fake_cli, [ending({"gateway-model": GATEWAY_MODEL}, 0.0)])
    result = run_delegation(alone.agent, small, make_mandate()).result
    assert result.status == COMPLETED
    assert (result.usage.cost, result.usage.cost_basis) == (0.0, core.LOWER_BOUND)
    assert result.unenforced_budgets == ("cost",)
    priced = Harness(fake_cli, [ending({"m1": model_usage(1, 1, 0.2)}, 0.2)])
    result = run_delegation(priced.agent, budget, make_mandate()).result
    assert result.usage.cost_basis == ESTIMATED and result.unenforced_budgets == ()


def test_review_f_a_session_behind_a_gateway_leaves_the_cost_budget_unenforced(workspace, fake_cli):
    def ending(client):
        return result_message(
            client, model_usage={"m1": model_usage(1, 1, 0.2)}, total_cost_usd=0.2
        )

    gateway = "https://gateway.example/anthropic"
    harness = Harness(fake_cli, [ending], agent_kwargs={"base_url": gateway})
    mandate = make_mandate(destinations=("docs.python.org", "gateway.example"))
    request = request_for(workspace, budget=core.DelegationBudget(max_cost=1.0))
    result = run_delegation(harness.agent, request, mandate).result
    assert result.usage.cost_basis == core.LOWER_BOUND
    assert result.unenforced_budgets == ("cost",)


def test_review_f_the_harness_shell_comes_from_the_fixed_system_path(
    workspace, tmp_path, monkeypatch
):
    planted = tmp_path / "planted"
    planted.mkdir()
    bash = planted / "bash"
    bash.write_text("#!/bin/sh\n")
    bash.chmod(0o755)
    monkeypatch.setenv("PATH", f"{planted}:{os.environ.get('PATH', '')}")
    state = prepare_state(tmp_path / "s", workspace)
    try:
        env = harness_environment({}, state, scrub_tool_credentials=False)
        assert not env["SHELL"].startswith(str(planted))
        assert env["SHELL"] in ("/usr/bin/bash", "/bin/bash", "/bin/sh")
    finally:
        claude_code.release_state(state)


# --------------------------------------------------------------------------- review fixes: G


needs_permissions = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores directory permissions"
)


def _sessions_closed(state, mode):
    """A script step: change the state directory's ``sessions`` mode, then send ``message``."""

    def change(message):
        def step(client):
            (state / "sessions").chmod(mode)
            return message(client)

        return step

    return change


@needs_permissions
def test_review_g_no_resume_token_without_its_session_record(workspace, fake_cli, tmp_path):
    state = tmp_path / "state"
    unwritable = _sessions_closed(state, 0o500)
    script = [unwritable(lambda c: init_message(workspace)), result_message]
    harness = Harness(fake_cli, script, state_dir=state)
    try:
        outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    finally:
        (state / "sessions").chmod(0o700)
    result = outcome.result
    assert result.status == COMPLETED and result.session == "sess-1"
    assert result.resume_token is None
    assert result.resume_unavailable == (
        "its record could not be written to the state directory (PermissionError)"
    )
    assert str(state) not in json.dumps(result.to_dict())  # never the path
    notes = [event.text for event in events_of(outcome, ProgressEvent)]
    assert f"this session cannot be resumed: {result.resume_unavailable}" in notes
    assert list((state / "sessions").iterdir()) == []


@needs_permissions
def test_review_g_a_record_written_by_the_end_still_gives_the_token(workspace, fake_cli, tmp_path):
    state = tmp_path / "state"
    script = [
        _sessions_closed(state, 0o500)(lambda c: init_message(workspace)),
        _sessions_closed(state, 0o700)(result_message),  # writable again before the session ends
    ]
    harness = Harness(fake_cli, script, state_dir=state)
    result = run_delegation(harness.agent, request_for(workspace), make_mandate()).result
    assert result.resume_token is not None and result.resume_token.startswith("sess-1:")
    assert result.resume_unavailable == ""
    (record,) = (state / "sessions").iterdir()
    assert json.loads(record.read_text())["nonce"] == result.resume_token.rpartition(":")[2]


@needs_permissions
def test_review_g_a_resumed_session_keeps_its_earlier_record_and_token(
    workspace, fake_cli, tmp_path
):
    state = tmp_path / "state"
    first = Harness(fake_cli, [lambda c: init_message(workspace), result_message], state_dir=state)
    token = run_delegation(first.agent, request_for(workspace), make_mandate()).result.resume_token
    assert token is not None
    script = [_sessions_closed(state, 0o500)(lambda c: init_message(workspace)), result_message]
    again = Harness(fake_cli, script, state_dir=state)
    try:
        resumed = run_delegation(
            again.agent, request_for(workspace, resume=token), make_mandate()
        ).result
    finally:
        (state / "sessions").chmod(0o700)
    assert resumed.status == COMPLETED
    assert resumed.resume_token == token and resumed.resume_unavailable == ""


def test_review_g_an_executed_call_that_was_not_reported_lowers_observation(
    workspace, fake_cli, monkeypatch
):
    def broken(*args, **kwargs):
        raise RuntimeError("cannot read the exit code")

    monkeypatch.setattr(claude_code, "_exit_code", broken)
    script = [
        lambda client: init_message(workspace),
        Tool("Read", {"file_path": os.path.join(workspace, "src", "app.py")}, "r1"),
        lambda client: result_message(client),
    ]
    harness = Harness(fake_cli, script)
    outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    assert events_of(outcome, ActionEvent) == []  # the call ran but was not reported
    assert outcome.result.status == COMPLETED
    assert outcome.result.control == CONTROL_PER_ACTION  # it was still decided
    assert outcome.result.observation == OBSERVATION_FINAL_ONLY


def test_review_g_a_reaper_that_fails_is_reported(workspace, fake_cli, monkeypatch):
    def broken(marker, launcher, **kwargs):
        raise RuntimeError("no /proc here")

    monkeypatch.setattr(claude_code, "reap_session_processes", broken)
    harness = Harness(fake_cli, [lambda c: init_message(workspace), result_message])
    outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    notes = [event.text for event in events_of(outcome, ProgressEvent)]
    assert "what the session left running could not be ended (RuntimeError)" in notes
    assert outcome.result.status == COMPLETED


# --------------------------------------------------------------------------- review fixes: H


def test_review_h_the_adapters_clean_up_is_not_the_delegates_time(workspace, fake_cli, monkeypatch):
    """The reviewer's reproduction: Claude Code returns its result at once, the adapter's
    clean-up (here the reaper) takes 1.5 s, and the wall limit is 1.0 s."""

    def slow_reaper(marker, launcher, **kwargs):
        time.sleep(1.5)
        return 0

    monkeypatch.setattr(claude_code, "reap_session_processes", slow_reaper)
    harness = Harness(fake_cli, [lambda c: init_message(workspace), result_message])
    request = request_for(workspace, budget=core.DelegationBudget(max_wall_seconds=1.0))
    outcome = run_delegation(harness.agent, request, make_mandate())
    result = outcome.result
    assert (result.status, result.error, result.over_budget) == (COMPLETED, None, ())
    assert result.consumed.wall_seconds is not None and result.consumed.wall_seconds < 1.0
    assert [
        record.event for record in outcome.events if isinstance(record.event, core.BudgetEvent)
    ] == []


def test_review_h_no_resume_token_for_a_record_removed_during_the_session(
    workspace, fake_cli, tmp_path
):
    state = tmp_path / "state"

    def remove_records(client):
        for record in (state / "sessions").iterdir():  # what a delegate's command could do
            record.unlink()
        return result_message(client)

    harness = Harness(
        fake_cli, [lambda c: init_message(workspace), remove_records], state_dir=state
    )
    outcome = run_delegation(harness.agent, request_for(workspace), make_mandate())
    result = outcome.result
    assert result.status == COMPLETED and result.resume_token is None
    assert result.resume_unavailable == (
        "its record in the state directory was removed or changed during the session"
    )
    notes = [event.text for event in events_of(outcome, ProgressEvent)]
    assert f"this session cannot be resumed: {result.resume_unavailable}" in notes


def test_review_h_no_resume_token_for_a_record_changed_during_the_session(
    workspace, fake_cli, tmp_path
):
    state = tmp_path / "state"

    def rebind(client):
        for record in (state / "sessions").iterdir():
            data = json.loads(record.read_text())
            record.write_text(json.dumps({**data, "workspace_identity": "elsewhere"}))
        return result_message(client)

    harness = Harness(fake_cli, [lambda c: init_message(workspace), rebind], state_dir=state)
    result = run_delegation(harness.agent, request_for(workspace), make_mandate()).result
    assert result.resume_token is None and "removed or changed" in result.resume_unavailable
