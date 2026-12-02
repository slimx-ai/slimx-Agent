"""Claude Code as a SlimX delegate, through the Claude Agent SDK (extra ``[claude]``).

``ClaudeCodeAgent`` implements :class:`~slimx_agent.delegation.ExternalAgent` over the SDK's
long-lived ``ClaudeSDKClient``, so guidance and interrupt work while the harness runs. Verified
against ``claude-agent-sdk`` 0.2.189, which bundles Claude Code 2.1.332.

**What this module starts.** Nothing itself, and no command line an agent or a model chose (the
package executes no command; ``AGENTS.md``). The SDK starts the one harness, through the launcher
this module writes (:func:`write_launcher`); this module signals only processes of the harness it
started (:func:`reap_session_processes`, which reads ``/proc`` of every process of the user to
find them). ``docs/delegation.md`` lists the whole surface.

**What the host governs.** Every tool call passes a ``PreToolUse`` hook (no matcher: all tools,
``on_failure="block"``, which the SDK refuses to start without). The hook classifies the call
(:func:`classify`) and asks the host's ``decide``: ``Read``/``Glob``/``Grep``/``LS``/
``NotebookRead`` are reads of their (absolute) paths, a search without a ``path`` being pinned to
the workspace; ``Write``/``Edit``/``MultiEdit``/``NotebookEdit`` file changes; ``Bash``
(background or not, any timeout) a command; ``WebFetch`` the destination
:func:`~slimx_agent.delegation.url_destination` names and ``WebSearch`` ``web_search``;
``Agent``/``Task`` subagents; ``mcp__slimx_host__<name>`` the offered host capabilities; the
harness's bookkeeping (task list, its own background output, tool search, plan mode, structured
output) internal. Each mapped tool accepts only its known arguments (:data:`KNOWN_ARGUMENTS`),
its boolean ones only as real booleans. Everything else (``AskUserQuestion``, ``Skill``,
``Config``, ``Monitor``, scheduling, worktrees, other MCP servers, an unknown argument, Agent's
``isolation`` or ``cwd``, Bash's ``dangerouslyDisableSandbox: true``, a path starting with ``~``,
a glob that climbs or has an absolute brace alternative) is refused. A
hook that raises or cannot evaluate fails closed (deny). ``can_use_tool`` is the second line where
the CLI routes a call there, with the same decision. ``PostToolUse`` and ``PostToolUseFailure``
report each executed call as an action.

**What it cannot see.** A file a ``Bash`` command writes is seen only as that command line; the
runner's delta check judges it afterwards. This module confines no command itself: with the
credential scrub on, Claude Code runs the commands it spawns under bubblewrap, and what that
sandbox allows is the CLI's (only a live run shows it); built-in file tools run in the CLI
process and the host capability server in the host process, outside it. Server-side tools the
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
variables and the credential names (values never touch disk). The adapter sets ``HOME`` and
``TMPDIR`` to a fresh directory of the session's own and ``CLAUDE_CONFIG_DIR`` to the state
directory's ``config``, all outside the workspace (transcripts and session state never land in
the delegated source), ``CLAUDE_CODE_DISABLE_AUTO_MEMORY=1``,
``CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1``, ``DISABLE_AUTOUPDATER=1``, and by default
``CLAUDE_CODE_SUBPROCESS_ENV_SCRUB=1``. With it, Claude Code 2.1.332 (read from its own text) runs
the commands it spawns inside bubblewrap on Linux, without its credentials and with stand-ins
over home and repository files, and refuses to run them without bubblewrap, so the adapter
refuses to start there when ``bwrap`` is not on the harness's ``PATH``
(:func:`bubblewrap_problem`). A host that turns the scrub off (``scrub_tool_credentials=False``)
lets every command read the credential. ``env -i`` keeps variables out of the CLI's environment,
not out of reach: a process of the same user can read ``/proc/<pid>/environ`` of the host process
that called ``run_delegation``, so that process must hold no secret beyond the harness credential
(or the CLI must run as another user or in its own PID namespace). The real boundary is the
surrounding container (see ``docs/delegation.md``). Host variables that configure Claude Code
itself (``ANTHROPIC_*``, ``CLAUDE*``) are refused; a gateway is ``base_url``, a destination the
mandate must authorize.

**State and resume.** One session at a time uses a state directory (a lock); each gets a fresh
``home``, ``tmp`` and launcher (random name, created with ``O_EXCL | O_NOFOLLOW``) in a directory
of its own that is removed when it ends. Transcripts live in the shared ``config``. With the
default temporary directory they are deleted when the session ends and the agent does not offer
resume. Give ``state_dir`` (this user's own directory outside every workspace) to keep them: each
session is recorded with a nonce minted at its first start, the host's ``workspace_identity`` and
the mandate digest; its result carries ``resume_token`` (``<session>:<nonce>``), and a later
request with ``resume=<that token>`` continues that conversation (not its files) only with the
same workspace identity under the same mandate (:func:`resume_problem`; path, device and inode
are a sanity check, since a directory recreated at the same path often gets the same ones). The
delegate runs as the same user, so no directory of that user is out of its reach; these rules
stop reuse, not a delegate that rewrites the state directory.

**Authentication** stays with the SDK and the CLI: this module reads no credential. The CLI reads
``ANTHROPIC_API_KEY`` or ``CLAUDE_CODE_OAUTH_TOKEN`` (from ``claude setup-token``), or
``ANTHROPIC_AUTH_TOKEN`` for a gateway when named in ``credential_variables``, from the process
environment; stored logins are not used (``HOME`` and the config directory are private).
Anthropic's rule for the Agent SDK (agent-sdk overview, read 2026-12-02): "Unless previously
approved, Anthropic does not allow third party developers to offer claude.ai login or rate limits
for their products, including agents built on the Claude Agent SDK. Use the API key
authentication methods described in the Quickstart instead." A product offering this to others
uses API keys; a subscription token is for an operator's own use on their own machine.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import queue
import re
import secrets
import shlex
import shutil
import signal
import stat
import sys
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
    Mapping,
    Sequence,
)
from contextlib import suppress
from dataclasses import dataclass, replace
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
    LOWER_BOUND,
    MAX_ERROR_TEXT,
    NOT_TEXT,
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
    exception_text,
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
# never reads their values). ``credential_variables`` may name only these; a gateway's address is
# ``base_url``, a destination the mandate must authorize.
DEFAULT_CREDENTIAL_VARIABLES: tuple[str, ...] = ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN")
CREDENTIAL_VARIABLES: frozenset[str] = frozenset(
    {"ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN"}
)
# Claude Code's own configuration, which the adapter owns: never taken from the host's environment.
_HARNESS_VARIABLE = re.compile(r"^(?:ANTHROPIC_|CLAUDE)", re.IGNORECASE)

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
# The boolean arguments among those: a value present must be exactly True or False (the CLI may
# coerce 0, "" or "false" differently from Python's equality, so they are refused).
_BOOLEAN_ARGUMENTS: Mapping[str, frozenset[str]] = {
    "Read": frozenset({"allow_large"}),
    "Edit": frozenset({"replace_all"}),
    "Grep": frozenset({"-n", "-i", "multiline"}),
    "Bash": frozenset({"run_in_background", "dangerouslyDisableSandbox"}),
    "Agent": frozenset({"run_in_background"}),
    "Task": frozenset({"run_in_background"}),
    "TaskOutput": frozenset({"block"}),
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


def _said(value: object, default: str = "") -> str:
    """``value`` when the harness sent text, else ``default``: what it sends is never converted
    (no ``str()`` or format of a value it chose)."""
    return str.__str__(value) if isinstance(value, str) else default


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
    return sorted(_said(key, NOT_TEXT) for key in data if key not in known)


def _not_boolean(name: str, data: Mapping[str, Any]) -> list[str]:
    """The boolean arguments of ``name`` whose value is present but not exactly ``True`` or
    ``False`` (``0 == False`` in Python, so values are compared by type, never by equality)."""
    return sorted(
        key
        for key in _BOOLEAN_ARGUMENTS.get(name, ())
        if data.get(key) is not None and type(data.get(key)) is not bool
    )


def _escaping_alternative(pattern: str) -> bool:
    """Whether a glob can reach outside its base: ``..`` anywhere (also inside braces), or a brace
    alternative that is absolute or starts at a home directory (``{/etc,src}/*``)."""
    return ".." in pattern or ("{" in pattern and re.search(r"[{,]\s*[/~]", pattern) is not None)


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
    loose = _not_boolean(name, data)
    if loose:
        listed = redact(", ".join(loose), 200)
        return DelegateAction(OTHER, name, action_id, summary=f"{name} with non-boolean {listed}")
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
        if _escaping_alternative(climbing):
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
        if command is None or data.get("dangerouslyDisableSandbox") is True:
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


@dataclass
class HarnessState:
    """The private directories one session uses, outside the workspace: the state ``root``
    (locked for the session), the shared ``config`` (transcripts, kept for resume), and the
    session's own ``run`` directory holding a fresh ``home``, ``tmp``, the ``launcher`` and the
    ``pidfile`` the launcher writes its process id to."""

    root: str
    home: str
    tmp: str
    config: str
    launcher: str
    temporary: bool
    run: str
    lock: int

    @property
    def pidfile(self) -> str:
        return os.path.join(self.run, "launcher.pid")


_EXCLUSIVE: Final = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC


def _private_directory(path: str) -> None:
    """Make ``path`` a directory of this user, mode 0700 (created when missing); a symbolic link,
    something else, or another user's directory there is refused."""
    with suppress(FileExistsError):
        os.mkdir(path, 0o700)
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode):
        raise DelegationError(f"the harness state path {path} is a symbolic link")
    if not stat.S_ISDIR(info.st_mode):
        raise DelegationError(f"the harness state path {path} is not a directory")
    if info.st_uid != os.getuid():
        raise DelegationError(f"the harness state path {path} belongs to another user")
    os.chmod(path, 0o700)


def _lock_state(root: str) -> int:
    """Hold the state directory's lock for one session; another session holding it is refused."""
    import fcntl  # POSIX only, like the adapter (it refuses to start elsewhere)

    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        descriptor = os.open(os.path.join(root, "lock"), flags, 0o600)
    except OSError as error:
        raise DelegationError(f"the harness state directory cannot be locked: {error}") from None
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        os.close(descriptor)
        raise DelegationError(
            "the harness state directory is in use by another session (one at a time)"
            if isinstance(error, BlockingIOError)
            else f"the harness state directory cannot be locked: {error}"
        ) from None
    return descriptor


def prepare_state(state_dir: str | os.PathLike[str] | None, workspace: str) -> HarnessState:
    """Lock the private state directory (a temporary one by default) for one session and give the
    session a fresh directory of its own: ``home``, ``tmp`` and a launcher name nobody chose
    before, so nothing an earlier session left there is used again. ``config`` (transcripts) is
    shared by the sessions of one state directory, for resume. Every directory is this user's,
    mode 0700, never a symbolic link, never inside the workspace.

    The delegate runs as the same user, so it can write here too: no directory of this user is
    out of its reach. What this prevents is reuse: a later session never starts from a home, a
    temporary directory or a launcher an earlier one could have changed."""
    temporary = state_dir is None
    given = tempfile.mkdtemp(prefix="slimx-claude-") if state_dir is None else os.fspath(state_dir)
    given = os.path.abspath(given)
    root = os.path.realpath(given)
    if path_inside(workspace, root) or path_inside(root, workspace):
        if temporary:
            shutil.rmtree(root, ignore_errors=True)
        raise DelegationError("the harness state directory must lie outside the workspace")
    os.makedirs(os.path.dirname(given), exist_ok=True)
    _private_directory(given)
    lock = _lock_state(root)
    try:
        for name in ("config", "sessions", "runs"):
            _private_directory(os.path.join(root, name))
        run = tempfile.mkdtemp(prefix="run-", dir=os.path.join(root, "runs"))
        home, tmp = os.path.join(run, "home"), os.path.join(run, "tmp")
        os.mkdir(home, 0o700)
        os.mkdir(tmp, 0o700)
    except BaseException:
        os.close(lock)
        if temporary:
            shutil.rmtree(root, ignore_errors=True)
        raise
    return HarnessState(
        root,
        home,
        tmp,
        os.path.join(root, "config"),
        os.path.join(run, f"launch-{uuid.uuid4().hex}.sh"),
        temporary,
        run,
        lock,
    )


_DIRECTORY: Final = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _remove_tree(base: str, *names: str) -> None:
    """Remove ``base/names...`` without following a symbolic link on the way: ``base`` and each
    intermediate name are opened as directories without following a link, and the last name is
    removed relative to its parent's descriptor (``shutil.rmtree`` with ``dir_fd`` never follows
    a link inside the tree either). A link swapped in anywhere stops the removal there."""
    try:
        descriptor = os.open(base, _DIRECTORY)
    except OSError:
        return
    try:
        for name in names[:-1]:
            inner = os.open(name, _DIRECTORY, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = inner
        shutil.rmtree(names[-1], ignore_errors=True, dir_fd=descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def release_state(state: HarnessState) -> None:
    """End a session's use of its state: remove its own directory (the whole state directory
    when it was temporary) without following a symbolic link on the way, and release the lock.
    Safe to call twice."""
    if state.temporary:
        _remove_tree(os.path.dirname(state.root), os.path.basename(state.root))
    else:
        _remove_tree(state.root, "runs", os.path.basename(state.run))
    if state.lock >= 0:
        with suppress(OSError):
            os.close(state.lock)
        state.lock = -1


_NONCE = re.compile(r"^[0-9a-f]{32}$")


def new_nonce() -> str:
    """A random value minted when a session first starts; with the session id it makes the
    session's resume token (``<session>:<nonce>``)."""
    return secrets.token_hex(16)


def parse_resume_token(token: str) -> tuple[str, str] | None:
    """``(session, nonce)`` from a resume token, or ``None`` when ``token`` is not one."""
    session, separator, nonce = token.rpartition(":")
    if not separator or not session or not _NONCE.match(nonce):
        return None
    return session, nonce


def _session_record(state: HarnessState, session: str) -> str:
    name = hashlib.sha256(session.encode("utf-8", "surrogatepass")).hexdigest()
    return os.path.join(state.root, "sessions", f"{name}.json")


def _workspace_identity(workspace: str) -> dict[str, object]:
    info = os.stat(workspace)
    return {"workspace": os.path.realpath(workspace), "device": info.st_dev, "inode": info.st_ino}


def record_session(
    state: HarnessState, session: str, nonce: str, request: DelegationRequest
) -> None:
    """Record, in the state directory (never the workspace), what ``session`` is bound to: its
    ``nonce``, the host's ``workspace_identity``, the mandate digest, and the workspace's path,
    device and inode (a sanity check only). :func:`resume_problem` checks a resume against it."""
    record = {
        "session": session,
        "nonce": nonce,
        "workspace_identity": request.workspace_identity,
        "mandate_digest": request.mandate_digest,
        **_workspace_identity(request.workspace),
    }
    final = _session_record(state, session)
    partial = f"{final}.{uuid.uuid4().hex}.partial"
    with os.fdopen(os.open(partial, _EXCLUSIVE, 0o600), "w", encoding="utf-8") as handle:
        json.dump(record, handle)
    os.replace(partial, final)


def resume_problem(state: HarnessState, request: DelegationRequest) -> str | None:
    """Why ``request.resume`` may not continue here, or ``None``. It must be the resume token a
    result of this state directory carried (session and nonce, the nonce compared in constant
    time); the request must name the same ``workspace_identity`` (both may be absent) under the
    same mandate; and the workspace's path, device and inode must still match. Those last three
    are only a sanity check: a directory removed and recreated at the same path often gets the
    same device and inode, so only the host's identity, and the token it keeps with the
    workspace, tell the two apart."""
    token = request.resume
    if token is None:
        return None
    parsed = parse_resume_token(token)
    if parsed is None:
        return (
            "resume takes the resume_token of the session's result (<session>:<nonce>), not a "
            "bare session id"
        )
    session, nonce = parsed
    shown = redact(session, 80)
    try:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
        with os.fdopen(os.open(_session_record(state, session), flags), encoding="utf-8") as handle:
            record: object = json.loads(handle.read(65536))
    except FileNotFoundError:
        return (
            f"there is no record of session {shown} in this state directory; only a session "
            "started with it can be resumed"
        )
    except (OSError, ValueError):
        record = None
    if (
        not isinstance(record, dict)
        or record.get("session") != session
        or not isinstance(record.get("nonce"), str)
    ):
        return f"the record of session {shown} cannot be read"
    if not hmac.compare_digest(str(record["nonce"]), nonce):
        return f"the resume token does not match session {shown}"
    identity = _workspace_identity(request.workspace)
    if (
        record.get("workspace_identity") != request.workspace_identity
        or {key: record.get(key) for key in identity} != identity
    ):
        return f"session {shown} was started for another workspace; it continues only there"
    if record.get("mandate_digest") != request.mandate_digest:
        return f"session {shown} was started under another mandate; it continues only under it"
    return None


def bubblewrap_problem(path: str, *, platform: str | None = None) -> str | None:
    """Why Claude Code cannot scrub its credentials from the tools it spawns, or ``None``. On Linux
    the scrub (``CLAUDE_CODE_SUBPROCESS_ENV_SCRUB=1``) runs those tools inside bubblewrap, and the
    CLI refuses to run them without it ("bubblewrap is required for subprocess env scrubbing and
    isolation", Claude Code 2.1.332); ``path`` is the harness's ``PATH``."""
    if not (platform or sys.platform).startswith("linux"):
        return None
    if shutil.which("bwrap", path=path) is not None:
        return None
    return (
        "the credential scrub (CLAUDE_CODE_SUBPROCESS_ENV_SCRUB) needs bubblewrap (bwrap) on the "
        "harness's PATH on Linux: Claude Code runs the tools it spawns inside it and refuses to "
        "run them without it. Install bubblewrap, or pass scrub_tool_credentials=False knowing "
        "that every command can then read the harness's credential"
    )


def harness_environment(
    environment: Mapping[str, str],
    state: HarnessState,
    *,
    scrub_tool_credentials: bool,
    marker: str = "",
    base_url: str | None = None,
) -> dict[str, str]:
    """The environment given to the CLI as ``options.env``: the host's allowlisted variables and
    the adapter's own, with the session's ``marker`` (:data:`SESSION_MARKER`) when given and
    ``ANTHROPIC_BASE_URL`` when a ``base_url`` is. Never a credential (those stay in the process
    environment, by name). A host variable that configures Claude Code itself (``ANTHROPIC_*``,
    ``CLAUDE*``) or carries the marker is refused: the adapter owns those."""
    for name in environment:
        if _HARNESS_VARIABLE.match(name) or name == SESSION_MARKER:
            raise DelegationError(
                f"{name} configures Claude Code itself, which the adapter owns "
                "(a gateway is base_url=, which the mandate must authorize)"
            )
    owned = {
        "HOME": state.home,
        "TMPDIR": state.tmp,
        "CLAUDE_CONFIG_DIR": state.config,
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_AUTOUPDATER": "1",
        "CLAUDE_CODE_SUBPROCESS_ENV_SCRUB": "1" if scrub_tool_credentials else "0",
        # From the fixed system path, like env and setsid: never whatever comes first on the
        # host process's PATH.
        "SHELL": shutil.which("bash", path="/usr/bin:/bin") or "/bin/sh",
    }
    if marker:
        owned[SESSION_MARKER] = marker
    if base_url is not None:
        owned["ANTHROPIC_BASE_URL"] = base_url
    env = {name: value for name, value in environment.items() if name not in owned}
    env.setdefault("PATH", os.defpath)
    env.update(owned)
    return env


def launcher_script(
    env_binary: str,
    cli: str,
    keep: Sequence[str],
    *,
    setsid: str | None = None,
    pidfile: str | None = None,
) -> str:
    """A POSIX shell launcher that runs ``cli`` with only the variables named in ``keep`` (each
    passed only when set), in a new session when ``setsid`` names the program. With ``pidfile``
    it first writes its own process id there; it then ``exec``\\ s ``setsid``, ``env`` and the CLI,
    so that id is the CLI's (the process the reaper starts from). Names, never values, are
    written."""
    lines = ["#!/bin/sh", "# SlimX delegation: run Claude Code with only these variables.", ""]
    if pidfile is not None:
        lines.append(f"echo $$ > {shlex.quote(pidfile)}")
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
    """Write the launcher at ``state.launcher`` (a random name in the session's own directory),
    mode 0700, recording its process id in ``state.pidfile``. It is created exclusively: a file
    or a symbolic link already there is an error, never written through."""
    text = launcher_script(env_binary, cli, keep, setsid=setsid, pidfile=state.pidfile)
    with os.fdopen(os.open(state.launcher, _EXCLUSIVE, stat.S_IRWXU), "w", encoding="utf-8") as out:
        os.fchmod(out.fileno(), stat.S_IRWXU)
        out.write(text)
    return state.launcher


def read_launcher_pid(pidfile: str) -> int | None:
    """The process id the launcher recorded, or ``None`` (not written yet, or not a number)."""
    try:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
        with os.fdopen(os.open(pidfile, flags), encoding="ascii", errors="replace") as handle:
            text = handle.read(32).strip()
    except OSError:
        return None
    return int(text) if text.isdigit() and 1 < int(text) < 2**22 else None


def _process(proc: str, pid: int) -> tuple[int, int, bytes] | None:
    """``(parent id, session id, environment)`` of a live process of this user, or ``None``
    (gone, a zombie, or another user's process)."""
    try:
        with open(f"{proc}/{pid}/stat", encoding="utf-8", errors="replace") as handle:
            fields = handle.read().rsplit(")", 1)[1].split()
        with open(f"{proc}/{pid}/environ", "rb") as handle:
            environment = handle.read()
    except (OSError, IndexError):
        return None
    if len(fields) < 4 or fields[0] == "Z":
        return None
    return int(fields[1]), int(fields[3]), environment


def _qualifies(proc: str, pid: int, needle: bytes, launcher: int) -> bool:
    """Whether ``pid`` carries the session's marker itself and descends from the launcher: the
    launcher itself, a process whose parents lead to it, or one still in the session the
    launcher leads (a child orphaned when its parent exited keeps that session). Read afresh at
    each call."""
    found = _process(proc, pid)
    if found is None or needle not in found[2].split(b"\0"):
        return False
    parent, session, _ = found
    if pid == launcher or session == launcher:
        return True
    for _ in range(256):
        if parent <= 1:
            return False
        if parent == launcher:
            return True
        above = _process(proc, parent)
        if above is None:
            return False
        parent = above[0]
    return False


def _kill(proc: str, pid: int, needle: bytes, launcher: int) -> bool:
    """Signal ``pid`` only if it still qualifies when checked just before the signal. Where the
    platform has pidfds, the process is pinned first, so a pid reused in between is never
    signalled; elsewhere a reuse between that check and the signal remains possible."""
    pidfd_open = getattr(os, "pidfd_open", None)
    send = getattr(signal, "pidfd_send_signal", None)
    pidfd: int | None = None
    if pidfd_open is not None and send is not None:
        with suppress(OSError):
            pidfd = pidfd_open(pid)
    try:
        if not _qualifies(proc, pid, needle, launcher):
            return False
        if pidfd is not None and send is not None:
            send(pidfd, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
        return True
    except (ProcessLookupError, PermissionError):
        return False
    finally:
        if pidfd is not None:
            os.close(pidfd)


def reap_session_processes(
    marker: str, launcher: int | None, *, proc: str = "/proc", grace: float = 2.0
) -> int:
    """Kill what a session left running: each process of this user that carries
    ``SESSION_MARKER=marker`` in its own environment **and** descends from the ``launcher``
    process the adapter started (:func:`_qualifies`), checked again just before it is signalled.
    Never the caller itself. When the caller is PID 1 (a container's init), it also reaps the
    processes it killed and adopted. Returns how many processes were signalled. Linux only: it
    lists ``/proc`` and reads ``/proc/<pid>/stat`` and ``/proc/<pid>/environ`` of every process
    of this user, unrelated ones included, keeping what it reads in memory for the comparison
    and never logging it; without ``/proc`` or a known launcher it does nothing.

    What can remain: a process that cleared the marker from its environment, one that left the
    launcher's session after its parents exited, or one running as another user. With the same
    uid a delegate can also copy the marker into another process, which is why descent from the
    launcher is required too."""
    if not marker or launcher is None or not os.path.isdir(proc):
        return 0
    needle = f"{SESSION_MARKER}={marker}".encode()
    own = os.getpid()
    signalled: set[int] = set()
    deadline = time.monotonic() + grace
    while True:
        candidates = [
            int(name)
            for name in os.listdir(proc)
            if name.isdigit() and int(name) != own and _qualifies(proc, int(name), needle, launcher)
        ]
        if not candidates or time.monotonic() >= deadline:
            break
        for pid in candidates:
            if _kill(proc, pid, needle, launcher):
                signalled.add(pid)
        time.sleep(0.02)
    if own == 1:
        for pid in sorted(signalled):
            with suppress(ChildProcessError, OSError):
                os.waitpid(pid, os.WNOHANG)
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


_TOKEN_KEYS: tuple[str, ...] = (
    "inputTokens",
    "outputTokens",
    "cacheReadInputTokens",
    "cacheCreationInputTokens",
)


def usage_from_result(
    message: ResultMessage, message_tokens: int | None, *, gateway: bool = False
) -> DelegateUsage:
    """Usage for the session from its (cumulative) result.

    Tokens: from ``model_usage`` (all models, subagents included) as ``reported``; without it,
    the tokens summed from the stream's assistant messages, only a ``lower_bound`` (the stream
    does not show every call a session makes).

    Cost, the CLI's estimate: the larger of the per-model ``costUSD`` sum and ``total_cost_usd``.
    Claude Code (2.1.332) writes a numeric ``costUSD`` for every model, ``0`` for one it does not
    price, and keeps the fact that it could not price it to itself (a flag the result does not
    carry and the SDK does not expose). So the adapter infers it: a model with tokens and a cost
    of zero (or no cost at all) is unpriced, and the session's cost is then only a
    ``lower_bound`` (unknown when there is no figure at all). With ``gateway`` (a ``base_url``)
    every cost is a ``lower_bound``: the CLI's price table says nothing reliable about what a
    gateway charged. Anything malformed stays unknown."""
    models = message.model_usage or {}
    try:
        total = None if message.total_cost_usd is None else float(message.total_cost_usd)
        if not models:
            tokens = message_tokens
            cost_basis = LOWER_BOUND if gateway else ESTIMATED
            return DelegateUsage(
                tokens,
                UNKNOWN if tokens is None else LOWER_BOUND,
                total,
                UNKNOWN if total is None else cost_basis,
            )
        counts = {
            name: sum(_int(entry.get(key, 0)) for key in _TOKEN_KEYS)
            for name, entry in models.items()
        }
        prices = {name: entry.get("costUSD") for name, entry in models.items()}
        priced = [float(price) for price in prices.values() if price is not None]
        unpriced = any(
            price is None or (float(price) == 0.0 and counts[name] > 0)
            for name, price in prices.items()
        )
        figures = [
            figure for figure in (sum(priced) if priced else None, total) if figure is not None
        ]
        cost = max(figures) if figures else None
        if cost is None:
            basis = UNKNOWN
        else:
            basis = LOWER_BOUND if unpriced or gateway else ESTIMATED
        return DelegateUsage(sum(counts.values()), REPORTED, cost, basis)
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
    resume); one session at a time may use it. ``cli_path``: the Claude Code executable (default:
    the one bundled in the SDK wheel; the adapter never falls back to one found on ``PATH``).
    ``credential_variables``: which of :data:`CREDENTIAL_VARIABLES` the CLI may read its
    credential from. ``scrub_tool_credentials``: ask the CLI to keep its credential from the tools
    it spawns (on Linux it needs bubblewrap). ``base_url``: a gateway the CLI sends its model
    traffic to instead of Anthropic's API, a destination the mandate must authorize; any
    ``base_url``, even the default endpoint's, makes every cost a ``lower_bound`` (a cost budget
    is then unenforced).
    ``decision_timeout``: seconds the CLI waits for the host's decision before the hook fails,
    which blocks the call. ``client_factory`` replaces ``ClaudeSDKClient`` (tests).
    """

    name: Final = AGENT_NAME

    def __init__(
        self,
        *,
        state_dir: str | os.PathLike[str] | None = None,
        cli_path: str | os.PathLike[str] | None = None,
        credential_variables: Sequence[str] = DEFAULT_CREDENTIAL_VARIABLES,
        scrub_tool_credentials: bool = True,
        base_url: str | None = None,
        decision_timeout: float = 600.0,
        client_factory: ClientFactory | None = None,
    ) -> None:
        for name in credential_variables:
            if name not in CREDENTIAL_VARIABLES:
                raise DelegationError(
                    f"{name!r} is not one of Claude Code's credential variables "
                    f"({', '.join(sorted(CREDENTIAL_VARIABLES))}); a gateway is base_url=, "
                    "which the mandate must authorize"
                )
        if base_url is not None and url_destination(base_url) is None:
            raise DelegationError(
                "base_url must be an http(s) URL every parser reads the same way "
                "(no userinfo, percent-encoding or backslash)"
            )
        self._state_dir = None if state_dir is None else os.fspath(state_dir)
        self._cli_path = None if cli_path is None else os.fspath(cli_path)
        self._credentials = tuple(credential_variables)
        self._scrub = scrub_tool_credentials
        self._base_url = base_url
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
            model_endpoints=() if self._base_url is None else (self._base_url,),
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
        if self._scrub:
            problem = bubblewrap_problem(environment.get("PATH") or os.defpath)
            if problem is not None:
                raise DelegationUnsupported(problem)
        state = prepare_state(self._state_dir, request.workspace)
        try:
            refusal = resume_problem(state, request)
            if refusal is not None:
                raise DelegationError(refusal)
            env = harness_environment(
                environment,
                state,
                scrub_tool_credentials=self._scrub,
                marker=uuid.uuid4().hex,
                base_url=self._base_url,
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
            release_state(state)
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
        # A gateway (base_url) charges by its own prices: the CLI's cost figures are then only
        # lower bounds.
        self._gateway = "ANTHROPIC_BASE_URL" in environment
        self._accepting = True
        self._interrupt_requested = False
        self._close_requested = False
        self._connected = False
        self._decided: dict[str, DelegateAction] = {}
        self._refused: set[str] = set()
        self._seen_tools: dict[str, str] = {}
        self._tool_errors: dict[str, bool] = {}  # tool-use id -> whether its result was an error
        self._message_tokens: dict[str, int] = {}
        # A resumed session keeps the nonce of its first start; a new one mints its own.
        parsed = None if request.resume is None else parse_resume_token(request.resume)
        self._resumed = None if parsed is None else parsed[0]
        self._session_id = self._resumed or ""
        self._nonce = new_nonce() if parsed is None else parsed[1]
        self._launcher: int | None = None  # the CLI's process id, as the launcher recorded it
        self._recorded: set[str] = set()
        self._record_error = ""  # why the session record could not be written (no path)
        self._observation_lost = False  # an executed call's report failed (PostToolUse)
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
            resume=self._resumed,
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
            ident = _said(data.get("tool_use_id"), _said(tool_use_id))
            name = _said(data.get("tool_name"), "unknown")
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
        except Exception:  # noqa: BLE001 - observation never blocks the harness
            # The call ran but was not reported, so the session no longer observes every action.
            self._observation_lost = True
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
            result = self._failure(ERROR_INTERNAL, exception_text(exc))
        finally:
            # Before the result (and so before the runner's final inspection): what the session
            # left running is killed, so no late write lands after the delta is computed.
            launcher = self._launcher
            if launcher is None:
                launcher = read_launcher_pid(self._state.pidfile)
            try:
                reap_session_processes(self._marker, launcher)
            except Exception as exc:  # noqa: BLE001 - reported; the result still comes
                text = f"what the session left running could not be ended ({type(exc).__name__})"
                self._emit(ProgressEvent(text))
            self._record()
            release_state(self._state)
        # The resume token is decided here, after the last attempt to record the session and
        # after the delegate's processes were ended: only for a record that still holds.
        token, unavailable = self._settle_resume()
        result = replace(result, resume_token=token, resume_unavailable=unavailable)
        if unavailable:
            self._emit(ProgressEvent(f"this session cannot be resumed: {unavailable}"))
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

    def _record(self) -> None:
        """Record the session (with a kept state directory) for a later resume to be checked
        against: its nonce, workspace and mandate. A record that cannot be written means no
        resume token; why is kept for the result (the error's kind, never the path). A resumed
        session whose earlier record still matches keeps that record and its token."""
        session = self._session_id
        if self._state.temporary or not session or session in self._recorded:
            return
        try:
            record_session(self._state, session, self._nonce, self.request)
        except OSError as exc:
            if self._record_still_holds(session):
                self._recorded.add(session)
                return
            self._record_error = (
                f"its record could not be written to the state directory ({type(exc).__name__})"
            )
            return
        self._recorded.add(session)

    def _record_still_holds(self, session: str) -> bool:
        """Whether a record already in the state directory would accept this session's token for
        this request (a resumed session's earlier record). Anything unreadable: no."""
        try:
            token = f"{session}:{self._nonce}"
            return resume_problem(self._state, replace(self.request, resume=token)) is None
        except Exception:  # noqa: BLE001 - a record that cannot be checked does not hold
            return False

    def _settle_resume(self) -> tuple[str | None, str]:
        """The result's resume token (``<session>:<nonce>``, what a later request passes as
        ``resume``) and, without one although the state directory is kept, why. A token is
        handed out only while the session's record still holds: written by this session (or a
        resumed one's earlier record) and, read back now, still accepting it. A record removed
        or changed during the session (a command of the delegate can do that) means no token."""
        session = self._session_id
        if self._state.temporary or not session:
            return None, ""
        if session not in self._recorded:
            why = self._record_error or "its record was not written to the state directory"
            return None, why
        if not self._record_still_holds(session):
            why = "its record in the state directory was removed or changed during the session"
            return None, why
        return f"{session}:{self._nonce}", ""

    def _labels(self) -> tuple[str, str]:
        if not self._connected:
            return CONTROL_ENVIRONMENT_ONLY, OBSERVATION_FINAL_ONLY
        lost = self._observation_lost
        return CONTROL_PER_ACTION, OBSERVATION_FINAL_ONLY if lost else OBSERVATION_PER_ACTION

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
            return self._failure(ERROR_HARNESS_UNAVAILABLE, exception_text(exc))
        except Exception as exc:  # noqa: BLE001 - a session that cannot start fails
            return self._failure(ERROR_START, exception_text(exc))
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
            return self._failure(
                ERROR_EXECUTION, f"the harness process failed: {exception_text(exc)}"
            )
        except Exception as exc:  # noqa: BLE001 - reported as a failed session
            return self._failure(ERROR_INTERNAL, exception_text(exc))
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
                self._emit(
                    ProgressEvent(
                        f"the host's {kind} did not reach Claude Code: {exception_text(exc)}"
                    )
                )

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
        """The tokens counted so far: a lower bound until a result gives the session's total
        (a turn cut off mid-way never reports its own)."""
        if not self._message_tokens:
            return UNKNOWN_USAGE
        return DelegateUsage(sum(self._message_tokens.values()), LOWER_BOUND)

    def _on_message(self, message: Message) -> None:
        if isinstance(message, SystemMessage) and message.subtype == "init":
            data = message.data
            self._session_id = _said(data.get("session_id"), self._session_id)
            self._record()
            if self._launcher is None:  # read before any tool of the delegate has run
                self._launcher = read_launcher_pid(self._state.pidfile)
            self._model = _said(data.get("model"))
            version = _said(data.get("claude_code_version"))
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
            message,
            sum(self._message_tokens.values()) if self._message_tokens else None,
            gateway=self._gateway,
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
    "CREDENTIAL_VARIABLES",
    "DEFAULT_CREDENTIAL_VARIABLES",
    "HOOK_FIELDS",
    "HOST_SERVER",
    "SDK_PROCESS_VARIABLES",
    "SDK_VERSION",
    "ClaudeCodeAgent",
    "ClaudeCodeSession",
    "HarnessState",
    "bubblewrap_problem",
    "classify",
    "error_for",
    "harness_environment",
    "launcher_script",
    "objective_prompt",
    "parse_resume_token",
    "prepare_state",
    "read_launcher_pid",
    "reap_session_processes",
    "record_session",
    "release_state",
    "resume_problem",
    "system_instructions",
    "usage_from_result",
]
