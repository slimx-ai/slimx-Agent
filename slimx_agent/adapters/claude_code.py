"""Claude Code as a SlimX delegate, through the Claude Agent SDK (extra ``[claude]``).

``ClaudeCodeAgent`` implements :class:`~slimx_agent.delegation.ExternalAgent` over the SDK's
long-lived ``ClaudeSDKClient``, so guidance and interrupt work while the harness runs. Verified
against ``claude-agent-sdk`` 0.2.189, which bundles Claude Code 2.1.332.

**What the host governs.** Every tool call passes a ``PreToolUse`` hook (no matcher: all tools,
``on_failure="block"``, which the SDK refuses to start without). The hook classifies the call
(:func:`classify`) and asks the host's ``decide``: ``Read``/``Glob``/``Grep``/``LS``/
``NotebookRead`` are reads of their (absolute) paths, a search without a ``path`` being pinned to
the workspace; ``Write``/``Edit``/``MultiEdit``/``NotebookEdit`` file changes; ``Bash``
(background or not, any timeout) a command; ``WebFetch`` the destination
:func:`~slimx_agent.delegation.url_destination` names and ``WebSearch`` ``web_search``;
``Agent``/``Task`` subagents; ``mcp__slimx_host__<name>`` the offered host capabilities; the
harness's bookkeeping (task list, its own background output, tool search, plan mode, structured
output) internal. Each mapped tool accepts only its known arguments (:data:`KNOWN_ARGUMENTS`).
Everything else (``AskUserQuestion``, ``Skill``, ``Config``, ``Monitor``, scheduling, worktrees,
other MCP servers, an unknown argument, Agent's ``isolation`` or ``cwd``, Bash's
``dangerouslyDisableSandbox: true``, a path starting with ``~``, a climbing glob) is refused. A
hook that raises or cannot evaluate fails closed (deny). ``can_use_tool`` is the second line where
the CLI routes a call there, with the same decision. ``PostToolUse`` and ``PostToolUseFailure``
report each executed call as an action.

**What it cannot see.** A file a ``Bash`` command writes is seen only as that command line; the
runner's delta check judges it afterwards. Built-in file tools and MCP servers run in the
harness process, outside any Bash sandbox; nothing here sandboxes Bash. Server-side tools the
API runs for the model (``ServerToolUseBlock``) never reach a hook: they are reported as actions
the host did not decide, which withdraws the ``per_action`` control label. A tool call the stream
shows that never reached a hook is reported the same way, except one cut off by an interrupt or a
close before it produced a successful result. A managed policy file on the machine still applies
(``setting_sources=[]`` stops user, project and local settings, ``CLAUDE.md`` and skills, not
managed policy). The objective is sent with ``verbatim_prompts`` so an ``@path`` in it is never
expanded into a file read that no hook sees.

**Environment.** The SDK merges ``options.env`` over the *whole* parent environment (verified in
``SubprocessCLITransport.connect``: ``{**os.environ, ..., **options.env}``), so ``env`` alone
cannot keep the parent's variables away. The adapter therefore starts the CLI through a private
launcher (``cli_path``) that ``exec``\\ s it under ``env -i`` with an explicit list of variable
*names*: the host's allowlisted environment, the adapter's own variables, the SDK's own control
variables and the credential names (values never touch disk). The adapter sets ``HOME``,
``TMPDIR`` and ``CLAUDE_CONFIG_DIR`` to a private directory outside the workspace (transcripts and
session state never land in the delegated source), ``CLAUDE_CODE_DISABLE_AUTO_MEMORY=1``,
``CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1``, ``DISABLE_AUTOUPDATER=1``, and by default
``CLAUDE_CODE_SUBPROCESS_ENV_SCRUB=1``, which asks the CLI to strip its credentials from the
environment of the tools it spawns (Bash, hooks, MCP stdio servers). The CLI needs its credential
in its own environment, so only that scrub keeps it from the tools; a host that turns it off
(``scrub_tool_credentials=False``) lets every command read the credential. The real boundary is
the surrounding container (see ``docs/delegation.md``).

**Resume.** Transcripts live in the private ``CLAUDE_CONFIG_DIR``. With the default temporary
directory they are deleted when the session ends and the agent does not offer resume. Give
``state_dir`` (a private directory outside every workspace) to keep them: a later request with
``resume=<session id>`` and the same workspace path continues that conversation (not its files).

**Authentication** stays with the SDK and the CLI: this module reads no credential. The CLI reads
``ANTHROPIC_API_KEY`` or ``CLAUDE_CODE_OAUTH_TOKEN`` (from ``claude setup-token``) from the
process environment; stored logins are not used (``HOME`` and the config directory are private).
Anthropic's rule for the Agent SDK (agent-sdk overview, read 2026-12-02): "Unless previously
approved, Anthropic does not allow third party developers to offer claude.ai login or rate limits
for their products, including agents built on the Claude Agent SDK. Use the API key
authentication methods described in the Quickstart instead." A product offering this to others
uses API keys; a subscription token is for an operator's own use on their own machine.
"""

from __future__ import annotations

import asyncio
import os
import queue
import re
import shlex
import shutil
import signal
import stat
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

try:
    import claude_agent_sdk
    from claude_agent_sdk import (
        AssistantMessage,
        ClaudeAgentOptions,
        ClaudeSDKClient,
        CLINotFoundError,
        HookContext,
        HookInput,
        HookJSONOutput,
        HookMatcher,
        Message,
        PermissionResult,
        PermissionResultAllow,
        PermissionResultDeny,
        PreToolUseHookSpecificOutput,
        ProcessError,
        ResultMessage,
        SdkMcpTool,
        ServerToolUseBlock,
        SystemMessage,
        TextBlock,
        ToolPermissionContext,
        ToolResultBlock,
        ToolUseBlock,
        UserMessage,
        create_sdk_mcp_server,
        tool,
    )
    from claude_agent_sdk.types import McpSdkServerConfig, McpServerConfig
except ImportError as error:  # pragma: no cover - exercised by the distribution check
    raise ImportError(
        "slimx_agent.adapters.claude_code needs the Claude Agent SDK: "
        "pip install 'slimx-agent[claude]'"
    ) from error

from slimx_agent import __version__
from slimx_agent.delegation import (
    ACTION_FAILED,
    APPROVALS_PER_ACTION,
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
    MAX_ERROR_TEXT,
    OBSERVATION_FINAL_ONLY,
    OBSERVATION_PER_ACTION,
    OTHER,
    OUTCOME_UNKNOWN,
    READ,
    REASON_ALLOWED,
    REASON_HOST_ERROR,
    REPORTED,
    SUBAGENT,
    SUCCEEDED,
    TOOL_CALL,
    UNKNOWN,
    UNKNOWN_USAGE,
    WEB,
    ActionDecision,
    ActionEvent,
    AgentCapabilities,
    ApprovalRequestedEvent,
    Decide,
    DelegateAction,
    DelegateError,
    DelegateUsage,
    DelegationError,
    DelegationRequest,
    DelegationResult,
    DelegationUnsupported,
    Emit,
    FailedEvent,
    FinishedEvent,
    GuidanceEvent,
    GuidanceRefused,
    InterruptedEvent,
    Invoke,
    ProgressEvent,
    StartedEvent,
    UsageEvent,
    path_inside,
    redact,
    url_destination,
)

AGENT_NAME: Final = "claude-code"
HOST_SERVER: Final = "slimx_host"
# A random value per session, in the CLI's environment and so in what it spawns: how the adapter
# finds what a session left running (:func:`reap_session_processes`).
SESSION_MARKER: Final = "SLIMX_DELEGATION_SESSION"
SDK_VERSION: Final = claude_agent_sdk.__version__

# The credential variables the CLI may read from the process environment (names only: this module
# never reads their values). A host behind a gateway adds e.g. ANTHROPIC_BASE_URL and
# ANTHROPIC_AUTH_TOKEN through ``credential_variables``.
DEFAULT_CREDENTIAL_VARIABLES: tuple[str, ...] = ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN")

# The variables the SDK's transport sets for the CLI itself (claude-agent-sdk 0.2.189,
# ``SubprocessCLITransport.connect``); the launcher keeps them.
SDK_PROCESS_VARIABLES: tuple[str, ...] = (
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_AGENT_SDK_VERSION",
    "CLAUDE_CODE_SDK_READS_SESSION_STATE",
    "CLAUDE_AGENT_SDK_CLIENT_APP",
    "CLAUDE_AGENT_SDK_DERIVED_CLIENT_APP",
    "PWD",
)

# Field names this module reads from the SDK's hook inputs (tests check them against the SDK).
HOOK_FIELDS: tuple[str, ...] = (
    "hook_event_name",
    "tool_name",
    "tool_input",
    "tool_use_id",
    "tool_response",
    "error",
    "is_interrupt",
)

_READ_FIELDS: Mapping[str, str] = {
    "Read": "file_path",
    "NotebookRead": "notebook_path",
    "LS": "path",
}
_WRITE_FIELDS: Mapping[str, str] = {
    "Write": "file_path",
    "Edit": "file_path",
    "MultiEdit": "file_path",
    "NotebookEdit": "notebook_path",
}
_SUBAGENT_TOOLS: frozenset[str] = frozenset({"Agent", "Task"})
_SEARCH_TOOLS: frozenset[str] = frozenset({"Glob", "Grep"})
STRUCTURED_OUTPUT: Final = "StructuredOutput"
_SUBAGENT_ARGUMENTS: frozenset[str] = frozenset(
    {"description", "prompt", "subagent_type", "model", "run_in_background"}
)
# The arguments each tool the classifier maps may carry; any other argument refuses the call, since
# a newer argument may widen what the tool does (Bash's ``dangerouslyDisableSandbox``, Agent's
# ``isolation: "remote"`` and ``cwd``, the attached-machine argument several tools gain). The sets
# for Read, Write, Edit, NotebookEdit, Bash, Glob, Grep, WebFetch, WebSearch, Agent, TaskStop,
# TaskUpdate, TodoWrite and ToolSearch were read from the input schemas in the bundled Claude Code
# 2.1.332; the others follow those tools' documented shapes (a mismatch refuses, never allows).
KNOWN_ARGUMENTS: Mapping[str, frozenset[str]] = {
    "Read": frozenset({"file_path", "offset", "limit", "pages", "allow_large"}),
    "NotebookRead": frozenset({"notebook_path", "cell_id"}),
    "LS": frozenset({"path", "ignore"}),
    "Glob": frozenset({"pattern", "path"}),
    "Grep": frozenset(
        {
            "pattern",
            "path",
            "glob",
            "output_mode",
            "-B",
            "-A",
            "-C",
            "context",
            "-n",
            "-i",
            "-o",
            "type",
            "head_limit",
            "offset",
            "multiline",
        }
    ),
    "Write": frozenset({"file_path", "content"}),
    "Edit": frozenset({"file_path", "old_string", "new_string", "replace_all"}),
    "MultiEdit": frozenset({"file_path", "edits"}),
    "NotebookEdit": frozenset({"notebook_path", "cell_id", "new_source", "cell_type", "edit_mode"}),
    "Bash": frozenset(
        {"command", "timeout", "description", "run_in_background", "dangerouslyDisableSandbox"}
    ),
    "WebFetch": frozenset({"url", "prompt", "offset"}),
    "WebSearch": frozenset({"query", "allowed_domains", "blocked_domains", "mode"}),
    "Agent": _SUBAGENT_ARGUMENTS,
    "Task": _SUBAGENT_ARGUMENTS,
    "TodoWrite": frozenset({"todos"}),
    "TaskCreate": frozenset({"subject", "description", "activeForm", "metadata"}),
    "TaskGet": frozenset({"taskId"}),
    "TaskList": frozenset(),
    "TaskUpdate": frozenset(
        {
            "taskId",
            "subject",
            "description",
            "activeForm",
            "status",
            "addBlocks",
            "addBlockedBy",
            "owner",
            "metadata",
        }
    ),
    "TaskOutput": frozenset({"task_id", "block", "timeout"}),
    "BashOutput": frozenset({"bash_id", "filter"}),
    "TaskStop": frozenset({"task_id", "shell_id"}),
    "KillShell": frozenset({"shell_id"}),
    "KillBash": frozenset({"shell_id"}),
    "ToolSearch": frozenset({"query", "max_results"}),
    "EnterPlanMode": frozenset(),
    "ExitPlanMode": frozenset({"plan"}),
}
# The harness's own bookkeeping: its task list, its own background command's output and stop,
# tool search, plan mode. (``StructuredOutput`` is bookkeeping too, keyed by the output schema.)
_INTERNAL_TOOLS: frozenset[str] = frozenset(
    {
        "TodoWrite",
        "TaskCreate",
        "TaskGet",
        "TaskList",
        "TaskUpdate",
        "TaskOutput",
        "BashOutput",
        "TaskStop",
        "KillShell",
        "KillBash",
        "ToolSearch",
        "EnterPlanMode",
        "ExitPlanMode",
    }
)
# The first Claude Code that honours ``verbatim_prompts`` (so an ``@path`` in a prompt is never
# expanded into a file read no hook sees); the SDK's own constant of the same meaning.
MINIMUM_CLI_VERSION: Final = "2.1.248"
_VERSION = re.compile(r"^\s*(\d{1,9})\.(\d{1,9})\.(\d{1,9})")
_ABORTED: frozenset[str] = frozenset({"aborted_streaming", "aborted_tools"})
_RESULT_ERRORS: Mapping[str, str] = {
    "error_max_turns": ERROR_MAX_TURNS,
    "error_max_budget_usd": ERROR_BUDGET,
    "error_max_structured_output_retries": ERROR_STRUCTURED_OUTPUT,
    "error_during_execution": ERROR_EXECUTION,
}
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_EXIT_CODE = re.compile(r"[Ee]xit code:? (\d{1,3})\b")
_POLL_SECONDS: Final = 0.02


class SdkClient(Protocol):
    """The part of ``ClaudeSDKClient`` this adapter uses (tests substitute a scripted double)."""

    async def connect(self, prompt: str | AsyncIterable[dict[str, Any]] | None = None) -> None: ...

    async def query(
        self, prompt: str | AsyncIterable[dict[str, Any]], session_id: str = "default"
    ) -> None: ...

    def receive_messages(self) -> AsyncIterator[Message]: ...

    async def interrupt(self) -> None: ...

    async def disconnect(self) -> None: ...


type ClientFactory = Callable[[ClaudeAgentOptions], SdkClient]


# --------------------------------------------------------------------------- classification


def _text(data: Mapping[str, Any], key: str) -> str | None:
    value = data.get(key)
    return value if isinstance(value, str) and value else None


def _home_relative(name: str, data: Mapping[str, Any]) -> bool:
    """Whether a file tool names a path starting with ``~``."""
    if name not in _READ_FIELDS and name not in _WRITE_FIELDS and name not in _SEARCH_TOOLS:
        return False
    keys = ("file_path", "notebook_path", "path", *(("pattern",) if name == "Glob" else ()))
    return any((_text(data, key) or "").startswith("~") for key in keys)


def _unknown_arguments(name: str, data: Mapping[str, Any]) -> list[str]:
    known = KNOWN_ARGUMENTS.get(name)
    if known is None:
        return []
    return sorted(str(key) for key in data if key not in known)


def _structured_output_fits(data: Mapping[str, Any], schema: Mapping[str, Any] | None) -> bool:
    """A ``StructuredOutput`` call carries the requested answer: only when an output schema was
    requested, and only its properties when that schema closes them."""
    if schema is None:
        return False
    properties = schema.get("properties")
    if schema.get("additionalProperties") is False:
        return isinstance(properties, Mapping) and all(key in properties for key in data)
    return True


def classify(
    tool_name: object,
    tool_input: object,
    action_id: str = "",
    *,
    workspace: str,
    server: str = HOST_SERVER,
    output_schema: Mapping[str, Any] | None = None,
) -> DelegateAction:
    """The contract's action for one Claude Code tool call. Paths are passed on exactly as the
    harness gave them (the policy checks them, and refuses a relative one); a call this function
    does not know, one with an argument outside its known set, or one whose input lacks what its
    kind needs comes out unclassified or without its claim, and is refused. A ``Glob`` or ``Grep``
    without a ``path`` has no claim here: the session pins it to the workspace first."""
    name = tool_name if isinstance(tool_name, str) and tool_name else "unknown"
    if not isinstance(tool_input, Mapping):
        return DelegateAction(OTHER, name, action_id, summary=f"{name} (input not readable)")
    data: Mapping[str, Any] = tool_input
    if name == STRUCTURED_OUTPUT:
        if _structured_output_fits(data, output_schema):
            return DelegateAction(INTERNAL, name, action_id)
        return DelegateAction(OTHER, name, action_id, summary=f"{name} outside the output schema")
    unknown = _unknown_arguments(name, data)
    if unknown:
        listed = redact(", ".join(unknown), 200)
        return DelegateAction(OTHER, name, action_id, summary=f"{name} with unknown {listed}")
    if _home_relative(name, data):
        # The harness may expand "~" to its own home, outside the workspace, while the engine's
        # path rule reads it literally: such a path is never taken as inside the workspace.
        return DelegateAction(OTHER, name, action_id, summary=f"{name} with a '~' path")
    if name in _READ_FIELDS:
        path = _text(data, _READ_FIELDS[name])
        return DelegateAction(READ, name, action_id, reads=(path,) if path else ())
    if name in _SEARCH_TOOLS:
        base = _text(data, "path")
        pattern = _text(data, "pattern")
        climbing = (pattern if name == "Glob" else _text(data, "glob")) or ""
        if ".." in climbing:  # also inside braces: "{..,src}/*"
            return DelegateAction(OTHER, name, action_id, summary=f"{name} that can climb")
        if base is None or (name == "Glob" and pattern is None):
            return DelegateAction(READ, name, action_id)
        reads: tuple[str, ...] = (base,)
        if name == "Glob" and pattern is not None:
            reads += (pattern if pattern.startswith("/") else f"{base}/{pattern}",)
        summary = f"{name.lower()} {pattern or ''} in {base}"
        return DelegateAction(READ, name, action_id, reads=reads, summary=summary)
    if name in _WRITE_FIELDS:
        path = _text(data, _WRITE_FIELDS[name])
        return DelegateAction(FILE_CHANGE, name, action_id, writes=(path,) if path else ())
    if name == "Bash":
        command = _text(data, "command")
        if command is None or data.get("dangerouslyDisableSandbox") not in (None, False):
            return DelegateAction(OTHER, name, action_id, summary=f"{name} outside its sandbox")
        background = " (background)" if data.get("run_in_background") is True else ""
        summary = f"run{background}: {command}"
        return DelegateAction(COMMAND, name, action_id, command=command, summary=summary)
    if name == "WebFetch":
        url = _text(data, "url") or ""
        host = url_destination(url)
        return DelegateAction(
            WEB, name, action_id, destinations=(host,) if host else (), summary=f"fetch {url}"
        )
    if name == "WebSearch":
        query = _text(data, "query") or ""
        return DelegateAction(
            WEB, name, action_id, destinations=("web_search",), summary=f"search: {query}"
        )
    if name in _SUBAGENT_TOOLS:
        description = _text(data, "description") or _text(data, "subagent_type") or ""
        return DelegateAction(SUBAGENT, name, action_id, summary=f"subagent: {description}")
    if name in _INTERNAL_TOOLS:
        return DelegateAction(INTERNAL, name, action_id)
    prefix = f"mcp__{server}__"
    if name.startswith(prefix) and len(name) > len(prefix):
        capability = name[len(prefix) :]
        return DelegateAction(
            TOOL_CALL, name, action_id, capability=capability, arguments=dict(data)
        )
    return DelegateAction(OTHER, name, action_id, summary=f"{name} (not classified)")


def _kind_of(tool_name: str, workspace: str) -> str:
    return classify(tool_name, {}, workspace=workspace).kind


def pinned_input(tool_name: object, tool_input: object, workspace: str) -> dict[str, Any] | None:
    """For a ``Glob`` or ``Grep`` without a ``path``: the same input with ``path`` set to the
    workspace (the harness would otherwise search its current directory, which moves); ``None``
    when nothing needs pinning."""
    if tool_name in _SEARCH_TOOLS and isinstance(tool_input, Mapping) and "path" not in tool_input:
        return {**tool_input, "path": workspace}
    return None


def cli_version_problem(version: object) -> str | None:
    """Why a reported Claude Code version may not run a delegation, or ``None``: it must be
    :data:`MINIMUM_CLI_VERSION` or later, so prompts are delivered verbatim."""
    match = _VERSION.match(version) if isinstance(version, str) else None
    if match is None:
        return f"Claude Code did not report its version; {MINIMUM_CLI_VERSION} or later is required"
    minimum = tuple(int(part) for part in MINIMUM_CLI_VERSION.split("."))
    if tuple(int(part) for part in match.groups()) < minimum:
        shown = redact(version, 40)
        return (
            f"Claude Code {shown} is older than {MINIMUM_CLI_VERSION}, the first version that "
            "delivers prompts verbatim (an '@path' would be expanded into an unchecked read)"
        )
    return None


# --------------------------------------------------------------------------- confinement


@dataclass(frozen=True)
class HarnessState:
    """The private directories one session uses, outside the workspace."""

    root: str
    home: str
    tmp: str
    config: str
    launcher: str
    temporary: bool


def prepare_state(state_dir: str | os.PathLike[str] | None, workspace: str) -> HarnessState:
    """Create (or reuse) the private state directory: ``home``, ``tmp`` and ``config`` inside it,
    mode 0700, never inside the workspace."""
    temporary = state_dir is None
    root = tempfile.mkdtemp(prefix="slimx-claude-") if state_dir is None else os.fspath(state_dir)
    root = os.path.realpath(root)
    if path_inside(workspace, root) or path_inside(root, workspace):
        if temporary:
            shutil.rmtree(root, ignore_errors=True)
        raise DelegationError("the harness state directory must lie outside the workspace")
    paths = {name: os.path.join(root, name) for name in ("home", "tmp", "config")}
    for path in (root, *paths.values()):
        os.makedirs(path, mode=0o700, exist_ok=True)
        os.chmod(path, 0o700)
    return HarnessState(
        root,
        paths["home"],
        paths["tmp"],
        paths["config"],
        os.path.join(root, "launch.sh"),
        temporary,
    )


def harness_environment(
    environment: Mapping[str, str],
    state: HarnessState,
    *,
    scrub_tool_credentials: bool,
    marker: str = "",
) -> dict[str, str]:
    """The environment given to the CLI as ``options.env``: the host's allowlisted variables and
    the adapter's own, with the session's ``marker`` (:data:`SESSION_MARKER`) when given. Never a
    credential (those stay in the process environment, by name)."""
    owned = {
        "HOME": state.home,
        "TMPDIR": state.tmp,
        "CLAUDE_CONFIG_DIR": state.config,
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_AUTOUPDATER": "1",
        "CLAUDE_CODE_SUBPROCESS_ENV_SCRUB": "1" if scrub_tool_credentials else "0",
        "SHELL": shutil.which("bash") or "/bin/sh",
    }
    if marker:
        owned[SESSION_MARKER] = marker
    env = {name: value for name, value in environment.items() if name not in owned}
    env.setdefault("PATH", os.defpath)
    env.update(owned)
    return env


def launcher_script(
    env_binary: str, cli: str, keep: Sequence[str], *, setsid: str | None = None
) -> str:
    """A POSIX shell launcher that runs ``cli`` with only the variables named in ``keep`` (each
    passed only when set), in a new session when ``setsid`` names the program (so what the
    harness leaves behind can be found by session). Names, never values, are written."""
    lines = ["#!/bin/sh", "# SlimX delegation: run Claude Code with only these variables.", ""]
    prefix = f"{shlex.quote(setsid)} " if setsid else ""
    lines.append(f"exec {prefix}{shlex.quote(env_binary)} -i \\")
    for name in sorted(set(keep)):
        if not _ENV_NAME.match(name):
            raise DelegationError(f"{name!r} is not an environment variable name")
        lines.append(f'  ${{{name}+"{name}=${name}"}} \\')
    lines.append(f'  {shlex.quote(cli)} "$@"')
    return "\n".join(lines) + "\n"


def write_launcher(
    state: HarnessState,
    env_binary: str,
    cli: str,
    keep: Sequence[str],
    *,
    setsid: str | None = None,
) -> str:
    with open(state.launcher, "w", encoding="utf-8") as handle:
        handle.write(launcher_script(env_binary, cli, keep, setsid=setsid))
    os.chmod(state.launcher, stat.S_IRWXU)
    return state.launcher


def _process_table(proc: str) -> Iterator[tuple[int, int, bytes]]:
    """``(pid, session id, environment)`` for each process of this user ``/proc`` shows."""
    for name in os.listdir(proc):
        if not name.isdigit():
            continue
        try:
            with open(f"{proc}/{name}/stat", encoding="utf-8", errors="replace") as handle:
                fields = handle.read().rsplit(")", 1)[1].split()
            with open(f"{proc}/{name}/environ", "rb") as handle:
                environment = handle.read()
        except (OSError, IndexError):
            continue  # gone, a zombie, or another user's process
        if fields and fields[0] != "Z":
            yield int(name), int(fields[3]), environment


def reap_session_processes(marker: str, *, proc: str = "/proc", grace: float = 2.0) -> int:
    """Kill what a session left running: every process of this user whose environment carries
    ``SESSION_MARKER=marker``, and every process in a session such a process belongs to (the
    launcher starts the CLI in its own session), never the caller's own session. Returns how many
    processes were signalled. Linux only (it reads ``/proc``); elsewhere it does nothing.

    What can remain: a process that both cleared its environment and left the session (a
    deliberate escape), or one running as another user."""
    if not marker or not os.path.isdir(proc):
        return 0
    needle = f"{SESSION_MARKER}={marker}".encode()
    own_session = os.getsid(0)
    own_pid = os.getpid()

    def targets() -> set[int]:
        table = list(_process_table(proc))
        sessions = {sid for _, sid, env in table if needle in env.split(b"\0")}
        sessions.discard(own_session)
        return {
            pid
            for pid, sid, env in table
            if pid != own_pid and (sid in sessions or needle in env.split(b"\0"))
        }

    signalled = targets()
    for pid in signalled:
        with suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)
    deadline = time.monotonic() + grace
    while targets() and time.monotonic() < deadline:
        time.sleep(0.02)
    return len(signalled)


def bundled_cli() -> str | None:
    """The Claude Code binary bundled in the installed SDK wheel, if there is one."""
    candidate = Path(claude_agent_sdk.__file__).parent / "_bundled" / "claude"
    return str(candidate) if candidate.is_file() else None


# --------------------------------------------------------------------------- prompts


def system_instructions(request: DelegationRequest) -> str:
    """Appended to Claude Code's own system prompt: the boundaries, from the mandate."""
    return (
        "You are a delegate of a SlimX host working on one bounded objective in a prepared "
        "workspace. The host decides each of your tool calls before it runs.\n"
        f"{request.authority}\n"
        "No person answers questions during this run: when something is ambiguous, choose the "
        "safest reasonable option within this authority and say so in your final summary."
    )


def objective_prompt(request: DelegationRequest) -> str:
    """The first user message: the objective, deliverables and context references."""
    parts = ["Objective:", request.objective.strip()]
    if request.deliverables:
        parts += ["", "Deliverables:", *(f"- {item}" for item in request.deliverables)]
    if request.context:
        parts += ["", "Context you may use (references):"]
        parts += [
            f"- {item.ref}" + (f": {item.description}" if item.description else "")
            for item in request.context
        ]
    closing = (
        "Work only in the current working directory. When you are done, reply with a short "
        "summary of what you changed and how you checked it."
    )
    parts += ["", closing]
    return "\n".join(parts)


# --------------------------------------------------------------------------- results


def _int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("not a token count")
    return value


def usage_from_result(message: ResultMessage, message_tokens: int | None) -> DelegateUsage:
    """Usage for the session from its (cumulative) result: tokens from ``model_usage`` (all
    models, subagents included) as reported, cost as the CLI's estimate. Without
    ``model_usage``: tokens summed from assistant messages, cost from ``total_cost_usd``.
    Anything missing or malformed stays unknown."""
    models = message.model_usage or {}
    tokens: int | None = None
    cost: float | None = None
    try:
        if models:
            tokens = sum(
                _int(entry.get(key, 0))
                for entry in models.values()
                for key in (
                    "inputTokens",
                    "outputTokens",
                    "cacheReadInputTokens",
                    "cacheCreationInputTokens",
                )
            )
            cost = float(sum(float(entry.get("costUSD", 0.0)) for entry in models.values()))
        else:
            tokens = message_tokens
            cost = None if message.total_cost_usd is None else float(message.total_cost_usd)
        return DelegateUsage(
            tokens,
            UNKNOWN if tokens is None else REPORTED,
            cost,
            UNKNOWN if cost is None else ESTIMATED,
        )
    except (ValueError, TypeError):
        return UNKNOWN_USAGE


def _message_tokens(usage: Mapping[str, Any] | None) -> int | None:
    if not usage:
        return None
    try:
        return sum(
            _int(usage.get(key, 0) or 0)
            for key in (
                "input_tokens",
                "output_tokens",
                "cache_read_input_tokens",
                "cache_creation_input_tokens",
            )
        )
    except ValueError:
        return None


def error_for(message: ResultMessage, assistant_error: str | None) -> DelegateError:
    """The typed failure for an unsuccessful result."""
    details = "; ".join(message.errors or []) or (message.result or "") or message.subtype
    if message.subtype in _RESULT_ERRORS:
        code = _RESULT_ERRORS[message.subtype]
    elif assistant_error == "authentication_failed":
        code = ERROR_AUTHENTICATION
    elif message.is_error:
        code = ERROR_API
        if message.api_error_status is not None:
            details = f"HTTP {message.api_error_status}: {details}"
    else:
        code = ERROR_EXECUTION
    return DelegateError(code, redact(details, MAX_ERROR_TEXT))


def _exit_code(response: object, error: object) -> int | None:
    if isinstance(response, Mapping):
        for key in ("exitCode", "exit_code", "returnCode", "code"):
            value = response.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    if isinstance(error, str):
        match = _EXIT_CODE.search(error)
        if match:
            return int(match.group(1))
    return None


# --------------------------------------------------------------------------- the agent


class ClaudeCodeAgent:
    """Claude Code behind the delegation contract. One instance may start many sessions.

    ``state_dir``: a private directory outside every workspace that keeps transcripts so a later
    request can resume (default: a temporary directory removed after each session, and no
    resume). ``cli_path``: the Claude Code executable (default: the one bundled in the SDK wheel;
    the adapter never falls back to one found on ``PATH``). ``credential_variables``: the names
    of the variables the CLI may read its credential from. ``decision_timeout``: seconds the CLI
    waits for the host's decision before the hook fails, which blocks the call. ``client_factory``
    replaces ``ClaudeSDKClient`` (tests).
    """

    name: Final = AGENT_NAME

    def __init__(
        self,
        *,
        state_dir: str | os.PathLike[str] | None = None,
        cli_path: str | os.PathLike[str] | None = None,
        credential_variables: Sequence[str] = DEFAULT_CREDENTIAL_VARIABLES,
        scrub_tool_credentials: bool = True,
        decision_timeout: float = 600.0,
        client_factory: ClientFactory | None = None,
    ) -> None:
        for name in credential_variables:
            if not isinstance(name, str) or not _ENV_NAME.match(name):
                raise DelegationError(f"{name!r} is not an environment variable name")
        self._state_dir = None if state_dir is None else os.fspath(state_dir)
        self._cli_path = None if cli_path is None else os.fspath(cli_path)
        self._credentials = tuple(credential_variables)
        self._scrub = scrub_tool_credentials
        self._decision_timeout = decision_timeout
        self._factory: ClientFactory = client_factory or ClaudeSDKClient

    @property
    def capabilities(self) -> AgentCapabilities:
        return AgentCapabilities(
            guidance=True,
            interrupt=True,
            resume=self._state_dir is not None,
            approvals=APPROVALS_PER_ACTION,
            changed_input=True,
            action_events=True,
            host_tools=True,
            structured_output=True,
        )

    def _cli(self) -> str:
        cli = self._cli_path or bundled_cli()
        if cli is None:
            raise DelegationError(
                "the Claude Agent SDK wheel carries no bundled Claude Code; pass cli_path"
            )
        if not (os.path.isfile(cli) and os.access(cli, os.X_OK)):
            raise DelegationError("the Claude Code executable is missing or not executable")
        # The SDK wheel records its bundled CLI's version beside it: check it before anything
        # starts. Any CLI's version is checked again when its session reports it.
        record = os.path.join(os.path.dirname(cli), "claude.version")
        if os.path.isfile(record):
            with open(record, encoding="utf-8") as handle:
                problem = cli_version_problem(handle.read(64))
            if problem is not None:
                raise DelegationUnsupported(problem)
        return os.path.realpath(cli)

    def start(
        self,
        request: DelegationRequest,
        decide: Decide,
        emit: Emit,
        *,
        environment: Mapping[str, str],
        invoke: Invoke,
    ) -> ClaudeCodeSession:
        if os.name != "posix":
            raise DelegationUnsupported(
                "the Claude Code adapter confines the harness environment on POSIX hosts only"
            )
        if request.resume is not None and self._state_dir is None:
            raise DelegationUnsupported("resume needs the state_dir the session ran with")
        env_binary = shutil.which("env", path="/usr/bin:/bin")
        if env_binary is None:
            raise DelegationError("the launcher needs /usr/bin/env")
        cli = self._cli()
        state = prepare_state(self._state_dir, request.workspace)
        try:
            env = harness_environment(
                environment, state, scrub_tool_credentials=self._scrub, marker=uuid.uuid4().hex
            )
            keep = [*env, *SDK_PROCESS_VARIABLES, *self._credentials]
            setsid = shutil.which("setsid", path="/usr/bin:/bin")
            launcher = write_launcher(state, env_binary, cli, keep, setsid=setsid)
            session = ClaudeCodeSession(
                request,
                decide,
                emit,
                invoke,
                state=state,
                environment=env,
                launcher=launcher,
                factory=self._factory,
                decision_timeout=self._decision_timeout,
            )
        except BaseException:
            if state.temporary:
                shutil.rmtree(state.root, ignore_errors=True)
            raise
        session.begin()
        return session


class ClaudeCodeSession:
    """One Claude Code session, run on its own event loop in a background thread. The host's
    ``send_guidance``, ``interrupt``, ``close`` and ``wait`` are safe from any thread."""

    def __init__(
        self,
        request: DelegationRequest,
        decide: Decide,
        emit: Emit,
        invoke: Invoke,
        *,
        state: HarnessState,
        environment: Mapping[str, str],
        launcher: str,
        factory: ClientFactory,
        decision_timeout: float,
    ) -> None:
        self.request = request
        self._decide = decide
        self._emit = emit
        self._invoke = invoke
        self._state = state
        self._factory = factory
        self._lock = threading.Lock()
        self._commands: queue.SimpleQueue[tuple[str, str, str]] = queue.SimpleQueue()
        self._outstanding: set[str] = set()
        self._guidance: dict[str, str] = {}  # message id -> guidance text
        self._marker = environment.get(SESSION_MARKER, "")
        self._accepting = True
        self._interrupt_requested = False
        self._close_requested = False
        self._connected = False
        self._decided: dict[str, DelegateAction] = {}
        self._refused: set[str] = set()
        self._seen_tools: dict[str, str] = {}
        self._tool_errors: dict[str, bool] = {}  # tool-use id -> whether its result was an error
        self._message_tokens: dict[str, int] = {}
        self._session_id = request.resume or ""
        self._model = ""
        self._assistant_error: str | None = None
        self._refusal: str | None = None  # set when the session must end at once (old CLI)
        self.stderr: deque[str] = deque(maxlen=40)
        self._result: DelegationResult | None = None
        self._done = threading.Event()
        self.options = self._options(environment, launcher, decision_timeout)
        self._thread = threading.Thread(target=self._thread_main, name="slimx-claude-code")
        self._thread.daemon = True

    # -- options ----------------------------------------------------------------------------

    def _host_server(self) -> McpSdkServerConfig:
        tools: list[SdkMcpTool[Any]] = []
        for capability in self.request.capabilities:
            schema: dict[str, Any] = {"properties": {}, **dict(capability.input_schema)}
            tools.append(
                tool(capability.name, capability.description, schema)(
                    self._capability_handler(capability.name)
                )
            )
        return create_sdk_mcp_server(HOST_SERVER, __version__, tools)

    def _capability_handler(
        self, name: str
    ) -> Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]:
        async def call(arguments: dict[str, Any]) -> dict[str, Any]:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(None, self._invoke, name, dict(arguments))
            return {"content": [{"type": "text", "text": result.text}], "is_error": result.is_error}

        return call

    def _options(
        self, environment: Mapping[str, str], launcher: str, decision_timeout: float
    ) -> ClaudeAgentOptions:
        request = self.request
        servers: dict[str, McpServerConfig] = {}
        if request.capabilities:
            servers[HOST_SERVER] = self._host_server()
        budget = request.budget
        return ClaudeAgentOptions(
            cwd=request.workspace,
            cli_path=launcher,
            setting_sources=[],
            strict_mcp_config=True,
            mcp_servers=servers,
            system_prompt={
                "type": "preset",
                "preset": "claude_code",
                "append": system_instructions(request),
            },
            permission_mode="default",
            max_turns=budget.max_turns,
            max_budget_usd=budget.max_cost,
            model=request.variant,
            resume=request.resume,
            hooks={
                "PreToolUse": [
                    HookMatcher(
                        matcher=None,
                        hooks=[self._pre_tool_use],
                        timeout=decision_timeout,
                        on_failure="block",
                    )
                ],
                "PostToolUse": [HookMatcher(matcher=None, hooks=[self._post_tool_use])],
                "PostToolUseFailure": [HookMatcher(matcher=None, hooks=[self._post_tool_use])],
            },
            can_use_tool=self._can_use_tool,
            env=dict(environment),
            output_format=(
                None
                if request.output_schema is None
                else {"type": "json_schema", "schema": dict(request.output_schema)}
            ),
            verbatim_prompts=True,
            client_app=f"slimx-agent/{__version__}",
            stderr=self._on_stderr,
        )

    def _on_stderr(self, line: str) -> None:
        self.stderr.append(redact(line, 500))

    # -- governance -------------------------------------------------------------------------

    async def _ask(self, action: DelegateAction) -> ActionDecision:
        loop = asyncio.get_running_loop()
        decision: object = await loop.run_in_executor(None, self._decide, action)
        allowed: object = getattr(decision, "allowed", None)
        if not isinstance(decision, ActionDecision) or not isinstance(allowed, bool):
            return ActionDecision.deny(
                "The host could not evaluate this action, so it is refused.", REASON_HOST_ERROR
            )
        return decision

    def _classify(self, tool_name: object, tool_input: object, ident: str) -> DelegateAction:
        return classify(
            tool_name,
            tool_input,
            ident,
            workspace=self.request.workspace,
            output_schema=self.request.output_schema,
        )

    async def _govern(self, tool_name: object, tool_input: object, ident: str) -> ActionDecision:
        """Classify, ask the host, and settle a changed input by asking again about the changed
        call: only an unchanged second allow lets it run. A search without a ``path`` is asked
        about, and runs, pinned to the workspace (:func:`pinned_input`)."""
        workspace = self.request.workspace
        pinned = pinned_input(tool_name, tool_input, workspace)
        changed: dict[str, Any] | None = pinned
        action = self._classify(tool_name, tool_input if pinned is None else pinned, ident)
        decision = await self._ask(action)
        if decision.allowed and decision.updated_input is not None:
            proposed = dict(decision.updated_input)
            proposed = pinned_input(tool_name, proposed, workspace) or proposed
            action = self._classify(tool_name, proposed, ident)
            confirmed = await self._ask(action)
            if confirmed.allowed and confirmed.updated_input is None:
                changed = proposed
            else:
                decision = ActionDecision.deny(
                    "The host changed this action and could not confirm the change.",
                    REASON_HOST_ERROR,
                )
        if decision.allowed:
            decision = ActionDecision(True, decision.reason, REASON_ALLOWED, changed)
        with self._lock:
            if decision.allowed:
                self._decided[ident] = action
            else:
                self._refused.add(ident)
        return decision

    async def _pre_tool_use(
        self, hook_input: HookInput, tool_use_id: str | None, context: HookContext
    ) -> HookJSONOutput:
        try:
            data: Mapping[str, object] = hook_input
            if data.get("hook_event_name") != "PreToolUse":
                raise ValueError("not a PreToolUse input")
            ident = data.get("tool_use_id") or tool_use_id or ""
            decision = await self._govern(data.get("tool_name"), data.get("tool_input"), str(ident))
        except Exception:  # noqa: BLE001 - a hook that cannot decide refuses
            decision = ActionDecision.deny(
                "The host could not evaluate this action, so it is refused.", REASON_HOST_ERROR
            )
        specific: PreToolUseHookSpecificOutput = {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow" if decision.allowed else "deny",
            "permissionDecisionReason": decision.reason
            or ("Allowed by the host." if decision.allowed else "Refused by the host."),
        }
        if decision.allowed and decision.updated_input is not None:
            specific["updatedInput"] = dict(decision.updated_input)
        return {"hookSpecificOutput": specific}

    async def _can_use_tool(
        self, tool_name: str, tool_input: dict[str, Any], context: ToolPermissionContext
    ) -> PermissionResult:
        ident = context.tool_use_id or ""
        try:
            action = self._classify(tool_name, tool_input, ident)
            self._emit(ApprovalRequestedEvent(action.kind, tool_name, action.describe(), ident))
            decision = await self._govern(tool_name, tool_input, ident)
        except Exception:  # noqa: BLE001 - an approval that cannot be decided is refused
            decision = ActionDecision.deny(
                "The host could not evaluate this action, so it is refused.", REASON_HOST_ERROR
            )
        if decision.allowed:
            changed = None if decision.updated_input is None else dict(decision.updated_input)
            return PermissionResultAllow(updated_input=changed)
        return PermissionResultDeny(message=decision.reason or "Refused by the host.")

    async def _post_tool_use(
        self, hook_input: HookInput, tool_use_id: str | None, context: HookContext
    ) -> HookJSONOutput:
        try:
            data: Mapping[str, object] = hook_input
            failed = data.get("hook_event_name") == "PostToolUseFailure"
            ident = str(data.get("tool_use_id") or tool_use_id or "")
            name = str(data.get("tool_name") or "unknown")
            with self._lock:
                action = self._decided.get(ident)
            decided = action is not None
            if action is None:
                action = self._classify(name, data.get("tool_input"), ident)
            if not failed:
                outcome = SUCCEEDED
            elif data.get("is_interrupt") is True:
                outcome = OUTCOME_UNKNOWN
            else:
                outcome = ACTION_FAILED
            code = _exit_code(data.get("tool_response"), data.get("error"))
            self._emit(
                ActionEvent(action.kind, name, action.describe(), outcome, code, ident, decided)
            )
        except Exception:  # noqa: BLE001, S110 - observation never blocks the harness
            pass
        return {}

    # -- host controls ----------------------------------------------------------------------

    def send_guidance(self, text: str) -> None:
        ident = str(uuid.uuid4())
        with self._lock:
            if not self._accepting:
                raise GuidanceRefused("the Claude Code session has ended")
            self._outstanding.add(ident)
            self._guidance[ident] = text
        self._commands.put(("guidance", text, ident))

    def interrupt(self) -> None:
        with self._lock:
            self._interrupt_requested = True
        self._commands.put(("interrupt", "", ""))

    def close(self) -> None:
        with self._lock:
            self._close_requested = True
            self._accepting = False
        self._commands.put(("close", "", ""))

    def wait(self, timeout: float | None = None) -> DelegationResult | None:
        self._done.wait(timeout)
        return self._result

    # -- the session --------------------------------------------------------------------------

    def begin(self) -> None:
        self._thread.start()

    def _thread_main(self) -> None:
        try:
            result = asyncio.run(self._main())
        except BaseException as exc:  # noqa: BLE001 - the session must always end with a result
            result = self._failure(ERROR_INTERNAL, f"{type(exc).__name__}: {exc}")
        finally:
            # Before the result (and so before the runner's final inspection): what the session
            # left running is killed, so no late write lands after the delta is computed.
            with suppress(Exception):
                reap_session_processes(self._marker)
            if self._state.temporary:
                shutil.rmtree(self._state.root, ignore_errors=True)
        with self._lock:
            self._accepting = False
            untaken = [
                self._guidance[ident] for ident in self._outstanding if ident in self._guidance
            ]
        for text in untaken:
            self._emit(
                GuidanceEvent(
                    text,
                    delivered=False,
                    reason="the session ended without confirming Claude Code took it in",
                )
            )
        self._result = result
        self._done.set()

    def _labels(self) -> tuple[str, str]:
        if self._connected:
            return CONTROL_PER_ACTION, OBSERVATION_PER_ACTION
        return CONTROL_ENVIRONMENT_ONLY, OBSERVATION_FINAL_ONLY

    def _failure(self, code: str, message: str) -> DelegationResult:
        tail = " | ".join(self.stderr)
        text = message if not tail else f"{message} (stderr: {tail})"
        error = DelegateError(code, redact(text, MAX_ERROR_TEXT))
        self._emit(FailedEvent(error))
        control, observation = self._labels()
        return DelegationResult(
            FAILED,
            summary=error.message,
            session=self._session_id or None,
            control=control,
            observation=observation,
            error=error,
            agent=AGENT_NAME,
            model=self._model,
        )

    async def _main(self) -> DelegationResult:
        client = self._factory(self.options)
        try:
            await client.connect()
        except CLINotFoundError as exc:
            return self._failure(ERROR_HARNESS_UNAVAILABLE, str(exc))
        except Exception as exc:  # noqa: BLE001 - a session that cannot start fails
            return self._failure(ERROR_START, f"{type(exc).__name__}: {exc}")
        self._connected = True
        try:
            if self._close_requested:
                return self._closed()  # closed while connecting: the objective is never sent
            first = str(uuid.uuid4())
            with self._lock:
                self._outstanding.add(first)
            await self._send(client, objective_prompt(self.request), first)
            return await self._drive(client)
        except ProcessError as exc:
            return self._failure(ERROR_EXECUTION, f"the harness process failed: {exc}")
        except Exception as exc:  # noqa: BLE001 - reported as a failed session
            return self._failure(ERROR_INTERNAL, f"{type(exc).__name__}: {exc}")
        finally:
            with suppress(Exception):
                await client.disconnect()

    async def _send(self, client: SdkClient, text: str, ident: str) -> None:
        message = {
            "type": "user",
            "message": {"role": "user", "content": text},
            "parent_tool_use_id": None,
            "uuid": ident,
        }

        async def stream() -> AsyncIterator[dict[str, Any]]:
            yield message

        await client.query(stream())

    async def _drive(self, client: SdkClient) -> DelegationResult:
        receive = asyncio.create_task(self._receive(client))
        commands = asyncio.create_task(self._command_loop(client, receive))
        try:
            return await receive
        except asyncio.CancelledError:
            if not self._close_requested:
                raise
            return self._closed()
        finally:
            commands.cancel()
            with suppress(asyncio.CancelledError):
                await commands

    async def _command_loop(self, client: SdkClient, receive: asyncio.Task[Any]) -> None:
        while True:
            try:
                kind, text, ident = self._commands.get_nowait()
            except queue.Empty:
                await asyncio.sleep(_POLL_SECONDS)
                continue
            if kind == "close":
                receive.cancel()
                return
            try:
                if kind == "interrupt":
                    await client.interrupt()
                else:
                    await self._send(client, text, ident)
            except Exception as exc:  # noqa: BLE001 - reported; the runner's limits still apply
                self._emit(ProgressEvent(f"the host's {kind} did not reach Claude Code: {exc}"))

    async def _receive(self, client: SdkClient) -> DelegationResult:
        async for message in client.receive_messages():
            if isinstance(message, ResultMessage):
                final = self._on_result(message)
                if final is not None:
                    return final
            else:
                self._on_message(message)
                if self._refusal is not None:  # the session ends here; the CLI is closed
                    return self._failure(ERROR_START, self._refusal)
        if self._close_requested:
            return self._closed()
        return self._failure(ERROR_EXECUTION, "Claude Code ended without a result")

    def _closed(self) -> DelegationResult:
        with self._lock:
            self._accepting = False
        self._report_undecided(stopped=True)
        self._emit(InterruptedEvent("closed by the host"))
        control, observation = self._labels()
        return DelegationResult(
            INTERRUPTED,
            summary="closed by the host",
            session=self._session_id or None,
            usage=self._partial_usage(),
            control=control,
            observation=observation,
            agent=AGENT_NAME,
            model=self._model,
        )

    def _partial_usage(self) -> DelegateUsage:
        if not self._message_tokens:
            return UNKNOWN_USAGE
        return DelegateUsage(sum(self._message_tokens.values()), REPORTED)

    def _on_message(self, message: Message) -> None:
        if isinstance(message, SystemMessage) and message.subtype == "init":
            data = message.data
            self._session_id = str(data.get("session_id") or self._session_id)
            self._model = str(data.get("model") or "")
            version = str(data.get("claude_code_version") or "")
            self._emit(StartedEvent(self._session_id, AGENT_NAME, version, self._model))
            if self._refusal is None:
                self._refusal = cli_version_problem(data.get("claude_code_version"))
            for server in data.get("mcp_servers") or []:
                if (
                    isinstance(server, Mapping)
                    and server.get("name") == HOST_SERVER
                    and server.get("status") != "connected"
                ):
                    status = server.get("status")
                    self._emit(ProgressEvent(f"host capabilities server is {status}"))
        elif isinstance(message, AssistantMessage):
            if message.error is not None:
                self._assistant_error = message.error
            for block in message.content:
                if isinstance(block, TextBlock):
                    if message.parent_tool_use_id is None and block.text.strip():
                        self._emit(ProgressEvent(block.text))
                elif isinstance(block, ToolUseBlock):
                    with self._lock:
                        self._seen_tools.setdefault(block.id, block.name)
                elif isinstance(block, ServerToolUseBlock):
                    kind = WEB if block.name in ("web_search", "web_fetch") else OTHER
                    summary = f"{block.name} run by the model provider, not decided by the host"
                    self._emit(
                        ActionEvent(kind, block.name, summary, OUTCOME_UNKNOWN, None, block.id)
                    )
            tokens = _message_tokens(message.usage)
            ident = message.message_id
            if tokens is not None and ident and self._message_tokens.get(ident) != tokens:
                self._message_tokens[ident] = tokens
                self._emit(UsageEvent(self._partial_usage()))
        elif isinstance(message, UserMessage) and isinstance(message.content, list):
            for item in message.content:
                if isinstance(item, ToolResultBlock):
                    with self._lock:
                        self._tool_errors[item.tool_use_id] = bool(item.is_error)

    def _report_undecided(self, *, stopped: bool) -> None:
        """Report every tool call the stream showed that never passed the host's decision: it
        withdraws the ``per_action`` label. A call with a successful result ran undecided. After
        an interrupt or a close, a call with no result or an error result is taken as cut off
        before it ran (its hook never fired); otherwise it is reported too."""
        with self._lock:
            seen = dict(self._seen_tools)
            known = set(self._decided) | self._refused
            errors = dict(self._tool_errors)
        for ident, name in seen.items():
            ran = errors.get(ident) is False
            if ident in known or (stopped and not ran):
                continue
            summary = f"{name}: not routed through the host's decision"
            kind = _kind_of(name, self.request.workspace)
            self._emit(ActionEvent(kind, name, summary, OUTCOME_UNKNOWN, None, ident))

    def _on_result(self, message: ResultMessage) -> DelegationResult | None:
        if message.session_id:
            self._session_id = message.session_id
        taken = set(message.user_message_uuids or ())
        if message.user_message_uuid:
            taken.add(message.user_message_uuid)
        ok = message.subtype == "success" and not message.is_error
        with self._lock:
            self._outstanding -= taken
            interrupted = self._interrupt_requested or message.terminal_reason in _ABORTED
            if ok and taken and self._outstanding and not interrupted:
                return None  # guidance sent during this turn starts another one
            # A result that names no message proves nothing: the session ends here, and any
            # guidance still outstanding is reported as not taken in (at the session's end).
            self._accepting = False
        usage = usage_from_result(
            message, sum(self._message_tokens.values()) if self._message_tokens else None
        )
        if usage != UNKNOWN_USAGE:
            self._emit(UsageEvent(usage))
        self._report_undecided(stopped=interrupted)
        control, observation = self._labels()
        common: dict[str, Any] = {
            "session": self._session_id or None,
            "usage": usage,
            "control": control,
            "observation": observation,
            "agent": AGENT_NAME,
            "model": self._model,
        }
        if interrupted:
            self._emit(InterruptedEvent("interrupted by the host"))
            return DelegationResult(INTERRUPTED, summary=message.result or "interrupted", **common)
        if ok:
            text = message.result or ""
            self._emit(FinishedEvent(text, message.structured_output))
            return DelegationResult(
                COMPLETED, summary=text, structured_output=message.structured_output, **common
            )
        error = error_for(message, self._assistant_error)
        self._emit(FailedEvent(error))
        return DelegationResult(FAILED, summary=error.message, error=error, **common)


__all__ = [
    "AGENT_NAME",
    "DEFAULT_CREDENTIAL_VARIABLES",
    "HOOK_FIELDS",
    "HOST_SERVER",
    "SDK_PROCESS_VARIABLES",
    "SDK_VERSION",
    "ClaudeCodeAgent",
    "ClaudeCodeSession",
    "HarnessState",
    "classify",
    "error_for",
    "harness_environment",
    "launcher_script",
    "objective_prompt",
    "prepare_state",
    "system_instructions",
    "usage_from_result",
]
