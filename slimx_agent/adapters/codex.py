"""Codex delegation through the official pinned Python SDK's app-server client.

Only escalation approvals are visible. The surrounding prepared environment remains the
execution boundary; this adapter neither executes model-chosen command lines nor reads auth.
See docs/delegation.md for the prepared Codex home, resume and observation limitations.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import queue
import re
import shlex
import stat
import tempfile
import threading
import tomllib
import uuid
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

try:
    from openai_codex import CodexConfig
    from openai_codex import __version__ as SDK_VERSION
    from openai_codex.client import CodexClient
    from openai_codex.models import Notification
except ImportError as exc:
    raise ImportError("install slimx-agent[codex] to use the Codex adapter") from exc

from slimx_agent import __version__
from slimx_agent import delegation as d
from slimx_agent.actions import schema_error

SUPPORTED_VERSION = "0.173.0"
AGENT_NAME = "codex"
MAX_RECORD = 65_536
MAX_ITEMS = 4096
_SAFE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TOKEN = re.compile(r"[0-9a-f]{32}\Z")
# Codex writes these ordinary preferences itself. Anything that can configure a provider,
# connector, hook, rules or permissions belongs in a separately reviewed runtime profile.
_HOME_CONFIG_KEYS = frozenset(
    {"projects", "notice", "tui", "history", "model", "model_reasoning_effort"}
)


class SdkClient(Protocol):
    """The official 0.173.0 low-level client surface used here; doubles implement this seam."""

    def start(self) -> None: ...
    def initialize(self) -> Any: ...
    def account_read(self, params: Any = None) -> Any: ...
    def thread_start(self, params: Any = None) -> Any: ...
    def thread_resume(self, thread_id: str, params: Any = None) -> Any: ...
    def turn_start(self, thread_id: str, input_items: Any, params: Any = None) -> Any: ...
    def next_turn_notification(self, turn_id: str) -> Notification: ...
    def turn_steer(self, thread_id: str, expected_turn_id: str, input_items: Any) -> Any: ...
    def turn_interrupt(self, thread_id: str, turn_id: str) -> Any: ...
    def close(self) -> None: ...


ClientFactory = Callable[[CodexConfig, Callable[[str, Any], Any]], SdkClient]


def _client(config: CodexConfig, handler: Callable[[str, Any], Any]) -> SdkClient:
    return CodexClient(config, approval_handler=handler)


def _wire(value: Any) -> dict[str, Any]:
    """SDK generated models or the SDK's UnknownNotification: retain only plain values."""
    if hasattr(value, "model_dump"):
        value = value.model_dump(by_alias=True, mode="json", warnings=False)
    elif hasattr(value, "params"):
        value = value.params
    return d._json_object(value)


def _private(path: Path) -> Path:
    path = path.absolute()
    if path.is_symlink() or path.resolve() != path:
        raise d.DelegationError("Codex state must not be reached through symbolic links")
    info = path.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise d.DelegationError("Codex state must be this user's private directory (mode 0700)")
    return path


def _read_bounded(path: Path) -> bytes:
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise d.DelegationError("Codex state must be an ordinary file")
        raw = handle.read(MAX_RECORD + 1)
    if len(raw) > MAX_RECORD:
        raise d.DelegationError("Codex state record exceeds its bound")
    return raw


def _read_record(path: Path) -> dict[str, Any]:
    return d._json_object(json.loads(_read_bounded(path)))


def _prepared_home(home: Path, workspace: Path) -> None:
    """Reject ambient extensions; never read auth.json, keyring material or transcripts."""
    config = home / "config.toml"
    if config.exists() or config.is_symlink():
        values = tomllib.loads(_read_bounded(config).decode("utf-8"))
        if set(values) - _HOME_CONFIG_KEYS:
            raise d.DelegationError(
                "use a prepared Codex home without custom runtime configuration"
            )
    if any(
        ((home / name).exists() or (home / name).is_symlink())
        for name in ("AGENTS.md", "AGENTS.override.md", "rules", "hooks.json", "skills", "plugins")
    ):
        raise d.DelegationError("use a prepared Codex home without instructions or extensions")
    for directory in (workspace, *workspace.parents):
        if (directory / ".codex" / "config.toml").exists() or (
            directory / ".codex" / "config.toml"
        ).is_symlink():
            raise d.DelegationError("the workspace ancestry contains Codex runtime configuration")


def _binding(request: d.DelegationRequest, home: Path) -> dict[str, Any]:
    info = os.stat(request.workspace)
    capabilities = [
        {"name": cap.name, "schema": dict(cap.input_schema), "level": int(cap.level)}
        for cap in request.capabilities
    ]
    return {
        "workspace": request.workspace,
        "identity": request.workspace_identity,
        "device": info.st_dev,
        "inode": info.st_ino,
        "mandate": request.mandate_digest,
        "home": str(home),
        "capabilities": hashlib.sha256(
            json.dumps(capabilities, sort_keys=True).encode()
        ).hexdigest(),
    }


def _config(environment: Mapping[str, str]) -> dict[str, Any]:
    return {
        "shell_environment_policy.inherit": "none",
        "shell_environment_policy.set": dict(environment),
        "shell_environment_policy.experimental_use_profile": False,
        "sandbox_workspace_write.network_access": False,
        "sandbox_workspace_write.exclude_tmpdir_env_var": True,
        "sandbox_workspace_write.exclude_slash_tmp": True,
        "web_search": "disabled",
        "agents.enabled": False,
        "features.multi_agent_v2": False,
        "features.apps": False,
        "features.hooks": False,
        "features.codex_hooks": False,
        "features.plugin_hooks": False,
        "plugins._default.enabled": False,
        "skills.bundled.enabled": False,
        "skills.include_instructions": False,
        "cloud.skills.enabled": False,
        "project_doc_max_bytes": 0,
        "analytics.enabled": False,
        "otel.exporter": "none",
        "otel.metrics_exporter": "none",
    }


def _launcher(directory: Path, environment: Mapping[str, str]) -> Path:
    """Strip the SDK's inherited parent environment before entering the official CLI.

    No values are written to disk. The script starts only the SDK-bundled harness, not a
    model-chosen command. It is intentionally POSIX-only like the descriptor-based runner.
    """
    from codex_cli_bin import bundled_codex_path  # type: ignore[import-untyped]

    names = sorted(environment)
    if any(_SAFE_NAME.fullmatch(name) is None for name in names):
        raise d.DelegationError("invalid harness environment variable name")
    assignments = " ".join(f'{name}="${{{name}}}"' for name in names)
    script = f'#!/bin/sh\nexec /usr/bin/env -i {assignments} {shlex.quote(str(bundled_codex_path()))} "$@"\n'
    path = directory / "launch"
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o700), "w"
    ) as handle:
        handle.write(script)
    return path


class CodexAgent:
    """One official SDK session per delegation. ``codex_home`` must be prepared and logged in.

    The operator explicitly selects that same-platform Codex home. Authentication is performed
    by Codex itself; this class does not log in, inspect, export or copy credentials. ``state_dir``
    stores only this adapter's scope-bound resume records, never credentials or transcripts.
    """

    name = AGENT_NAME

    def __init__(
        self,
        *,
        codex_home: str | os.PathLike[str],
        state_dir: str | os.PathLike[str],
        auth_mode: str = "chatgpt",
        client_factory: ClientFactory = _client,
    ) -> None:
        if auth_mode not in ("chatgpt", "apiKey"):
            raise ValueError("auth_mode must be chatgpt or apiKey")
        self.home = Path(codex_home)
        self.state = Path(state_dir)
        self.auth_mode = auth_mode
        self._factory = client_factory

    @property
    def capabilities(self) -> d.AgentCapabilities:
        endpoint = (
            "https://chatgpt.com/backend-api"
            if self.auth_mode == "chatgpt"
            else "https://api.openai.com/v1"
        )
        return d.AgentCapabilities(
            guidance=True,
            interrupt=True,
            resume=True,
            approvals=d.APPROVALS_ESCALATIONS_ONLY,
            action_events=True,
            host_tools=True,
            structured_output=True,
            model_endpoints=(endpoint,),
        )

    def start(
        self,
        request: d.DelegationRequest,
        decide: d.Decide,
        emit: d.Emit,
        *,
        environment: Mapping[str, str],
        invoke: d.Invoke,
    ) -> CodexSession:
        if os.name != "posix" or SDK_VERSION != SUPPORTED_VERSION:
            raise d.DelegationUnsupported(
                "Codex delegation requires POSIX and openai-codex 0.173.0"
            )
        home, state = _private(self.home), _private(self.state)
        if any(d.path_inside(request.workspace, path) for path in (home, state)):
            raise d.DelegationError(
                "Codex authentication and adapter state must be outside the workspace"
            )
        _prepared_home(home, Path(request.workspace))
        if any(re.match(r"(?i)(CODEX|OPENAI|AZURE|.*PROXY)", name) for name in environment):
            raise d.DelegationError(
                "configure Codex authentication in its prepared home, not inherited variables"
            )
        binding = _binding(request, home)
        record = None
        if request.resume is not None:
            if _TOKEN.fullmatch(request.resume) is None:
                raise d.DelegationError("invalid Codex resume token")
            record = _read_record(state / (request.resume + ".json"))
            if record.get("binding") != binding:
                raise d.DelegationError(
                    "Codex resume does not match this workspace, mandate or capabilities"
                )
        session = CodexSession(
            self, request, decide, emit, invoke, dict(environment), home, state, binding, record
        )
        session.begin()
        return session


class CodexSession:
    def __init__(
        self,
        agent: CodexAgent,
        request: d.DelegationRequest,
        decide: d.Decide,
        emit: d.Emit,
        invoke: d.Invoke,
        environment: dict[str, str],
        home: Path,
        state: Path,
        binding: dict[str, Any],
        record: dict[str, Any] | None,
    ) -> None:
        self.agent, self.request = agent, request
        self._decide, self._emit, self._invoke = decide, emit, invoke
        self._environment, self._home, self._state = environment, home, state
        self._binding, self._record = binding, record
        self._thread_id = "" if record is None else str(record["thread"])
        self._turn_id = ""
        self._starting_turn = False
        self._client: SdkClient | None = None
        self._done, self._closing = threading.Event(), threading.Event()
        self._ready = threading.Event()
        self._interrupting = threading.Event()
        self._commands: queue.Queue[tuple[str, str]] = queue.Queue()
        self._lock = threading.Lock()
        self._state_changed = threading.Condition()
        self._finishing = False
        self._guidance: dict[str, tuple[str, bool]] = {}
        self._guidance_emitters = 0
        self._close_lock = threading.Lock()
        self._closer: threading.Thread | None = None
        self._unfinished: set[str] = set()
        self._items: dict[str, dict[str, Any]] = {}
        self._reported: set[str] = set()
        self._calls: set[str] = set()
        self._allowed: set[str] = set()
        self._summary = ""
        self._usage = d.UNKNOWN_USAGE
        self._total: int | None = None
        self._baseline = 0 if record is None else record.get("total")
        self._observation = d.OBSERVATION_PER_ACTION
        self._model = request.variant or ""
        self._result: d.DelegationResult | None = None
        self._lease: int | None = None
        self._thread = threading.Thread(target=self._run, name="slimx-codex", daemon=True)
        self._controller = threading.Thread(
            target=self._control, name="slimx-codex-control", daemon=True
        )

    def begin(self) -> None:
        self._lease = os.open(
            self._home / ".slimx-delegation.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
        )
        try:
            fcntl.flock(self._lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(self._lease)
            self._lease = None
            raise d.DelegationError("this Codex home is already in use by a delegation") from exc
        self._controller.start()
        self._thread.start()

    def wait(self, timeout: float | None = None) -> d.DelegationResult | None:
        self._done.wait(timeout)
        return self._result

    def send_guidance(self, text: str) -> None:
        with self._state_changed:
            if self._finishing or self._done.is_set() or self._closing.is_set():
                raise d.GuidanceRefused("the Codex session has ended")
            if len(self._guidance) >= MAX_ITEMS:
                raise d.GuidanceRefused("too much Codex guidance is awaiting acknowledgement")
            ident = uuid.uuid4().hex
            self._guidance[ident] = (text, False)
            self._commands.put(("guidance", ident))

    def interrupt(self) -> None:
        self._interrupting.set()
        self._commands.put(("interrupt", ""))

    def close(self) -> None:
        self._closing.set()
        with self._state_changed:
            if self._closer is not None:
                return
            self._closer = threading.Thread(
                target=self._shutdown, name="slimx-codex-shutdown", daemon=True
            )
            closer = self._closer
        # Never put shutdown behind a request that needs the SDK reader to answer it.
        closer.start()

    def _close_sdk(self) -> None:
        with self._close_lock:
            if self._client is not None:
                self._client.close()

    def _shutdown(self) -> None:
        try:
            self._close_sdk()
        except Exception as exc:  # noqa: BLE001 - shutdown failure becomes bounded evidence
            self._emit(d.ProgressEvent(f"Codex close failed ({type(exc).__name__})"))

    def _guidance_result(self, ident: str, delivered: bool, reason: str) -> None:
        with self._state_changed:
            pending = self._guidance.pop(ident, None)
            if pending is None:
                return  # terminal settlement already accounted for this request
            self._guidance_emitters += 1

        def published() -> None:
            with self._state_changed:
                self._guidance_emitters -= 1
                self._state_changed.notify_all()

        d.emit_with_publication(
            self._emit, d.GuidanceEvent(pending[0], delivered, reason), published
        )

    def _finish_guidance(self) -> None:
        with self._state_changed:
            self._finishing = True  # admission and terminal settlement share this lock
            pending = tuple(self._guidance.items())
        for ident, (_, submitted) in pending:
            reason = (
                "Codex ended before guidance acknowledgement; delivery is unknown"
                if submitted
                else "Codex ended before taking queued guidance"
            )
            self._guidance_result(ident, False, reason)
        with self._state_changed:
            # This reservation ends when the runner records the event, before on_event.
            # Settlement waits for publication, never an SDK RPC or host callback delivery.
            self._state_changed.wait_for(lambda: self._guidance_emitters == 0)

    def _control(self) -> None:
        try:
            while not self._done.is_set():
                try:
                    kind, ident = self._commands.get(timeout=0.05)
                except queue.Empty:
                    continue
                client = self._client
                if kind == "guidance":
                    with self._state_changed:
                        pending = self._guidance.get(ident)
                        if pending is None or self._finishing:
                            continue
                        text = pending[0]
                        ready = client is not None and self._ready.is_set()
                        if ready:
                            self._guidance[ident] = (text, True)
                    if not ready:
                        self._guidance_result(ident, False, "Codex has not started its turn")
                        continue
                elif client is None or not self._ready.is_set():
                    continue
                assert client is not None
                try:
                    if kind == "interrupt":
                        client.turn_interrupt(self._thread_id, self._turn_id)
                    else:
                        client.turn_steer(self._thread_id, self._turn_id, text)
                        self._guidance_result(ident, True, "Codex acknowledged guidance")
                except Exception as exc:  # noqa: BLE001 - SDK failure becomes bounded evidence
                    if kind == "guidance":
                        self._guidance_result(
                            ident,
                            False,
                            f"Codex did not acknowledge guidance ({type(exc).__name__})",
                        )
                    else:
                        self._emit(d.ProgressEvent(f"Codex {kind} failed ({type(exc).__name__})"))
        finally:
            self._finish_guidance()

    def _approval(self, method: str, params: Any) -> Any:
        data = d._json_object(params)
        if self._starting_turn and not self._turn_id and isinstance(data.get("turnId"), str):
            self._turn_id = data["turnId"]
        # Never route a request from another thread/turn through this delegation's authority.
        if (
            data.get("threadId") != self._thread_id
            or data.get("turnId") != self._turn_id
            or self._closing.is_set()
            or self._finishing
        ):
            raise d.DelegationError("Codex requested an action outside the active delegation")
        if method == "item/tool/call":
            return self._tool(data)
        # approvalId identifies an escalation, while itemId links the actual action evidence.
        ident = data.get("itemId")
        if not isinstance(ident, str) or not ident:
            raise d.DelegationError("Codex approval has no identity")
        action: d.DelegateAction
        if method == "item/commandExecution/requestApproval":
            # Unbounded extra filesystem/network authority and session/rule amendments are
            # deliberately not translated into an ordinary command approval.
            if (
                data.get("additionalPermissions")
                or data.get("networkApprovalContext")
                or data.get("kind", "command") != "command"
                or data.get("environmentId")
                or not isinstance(data.get("cwd"), str)
                or not data.get("cwd")
            ):
                action = d.DelegateAction(
                    d.OTHER, "commandExecution", ident, summary="unsupported permission escalation"
                )
            else:
                cwd = data.get("cwd")
                action = d.DelegateAction(
                    d.COMMAND,
                    "commandExecution",
                    ident,
                    command=data.get("command"),
                    reads=(cwd,) if isinstance(cwd, str) else (),
                )
        elif method == "item/fileChange/requestApproval":
            with self._lock:
                item = self._items.get(str(data.get("itemId", "")), {})
            paths: list[str] = []
            for change in item.get("changes", []):
                paths.append(change.get("path", ""))
                moved = change.get("kind", {}).get("move_path")
                if moved is not None:
                    paths.append(moved)
            action = d.DelegateAction(d.FILE_CHANGE, "fileChange", ident, writes=tuple(paths))
            if data.get("grantRoot"):
                action = d.DelegateAction(
                    d.OTHER,
                    "fileChange",
                    ident,
                    summary="session-wide write authority is unsupported",
                )
        else:
            raise d.DelegationError("Codex requested an unsupported host interaction")
        self._emit(d.ApprovalRequestedEvent(action.kind, action.tool, action.describe(), ident))
        decision = self._decide(action)
        allowed = decision.allowed and decision.updated_input is None
        if allowed:
            self._allowed.add(str(data.get("itemId")))
        return {"decision": "accept" if allowed else "decline"}

    def _tool(self, data: dict[str, Any]) -> dict[str, Any]:
        name, ident = data.get("tool"), data.get("callId")
        if (
            not isinstance(name, str)
            or not isinstance(ident, str)
            or data.get("namespace") is not None
        ):
            raise d.DelegationError("malformed Codex host capability call")
        if ident in self._calls or len(self._calls) >= MAX_ITEMS:
            raise d.DelegationError("repeated or excessive Codex host capability calls")
        self._calls.add(ident)
        arguments = d._json_object(data.get("arguments"))
        action = d.DelegateAction(d.TOOL_CALL, name, ident, capability=name, arguments=arguments)
        decision = self._decide(action)
        if decision.allowed and decision.updated_input is None:
            reply = self._invoke(name, arguments)
            self._emit(
                d.ActionEvent(
                    d.TOOL_CALL,
                    name,
                    name,
                    d.ACTION_FAILED if reply.is_error else d.SUCCEEDED,
                    action_id=ident,
                    decided=True,
                )
            )
            self._reported.add(ident)
            with self._lock:
                self._unfinished.discard(ident)
        else:
            reply = d.CapabilityResult(decision.reason or "the host refused this capability", True)
        return {
            "contentItems": [{"type": "inputText", "text": reply.text}],
            "success": not reply.is_error,
        }

    def _notice(self, notification: Notification) -> dict[str, Any] | None:
        data = _wire(notification.payload)
        if data.get("threadId") != self._thread_id:
            raise d.DelegationError("Codex emitted evidence from another thread")
        method = notification.method
        if method in ("turn/started", "turn/completed"):
            turn = d._json_object(data.get("turn", {}))
            if turn.get("id") != self._turn_id:
                raise d.DelegationError("Codex emitted a lifecycle event for another turn")
            completed = method == "turn/completed"
            for item in turn.get("items", []):
                self._item(item, completed=completed)
            return turn if completed else None
        if data.get("turnId") != self._turn_id:
            raise d.DelegationError("Codex emitted evidence from another turn")
        if method in ("item/started", "item/completed"):
            self._item(data.get("item", {}), completed=method == "item/completed")
        elif method == "item/fileChange/patchUpdated":
            self._item(
                {
                    "id": data.get("itemId"),
                    "type": "fileChange",
                    "changes": data.get("changes", []),
                },
                completed=False,
            )
        elif method == "thread/tokenUsage/updated":
            total = data.get("tokenUsage", {}).get("total", {}).get("totalTokens")
            if (
                type(total) is not int
                or total < 0
                or self._baseline is None
                or total < self._baseline
            ):
                self._usage = d.UNKNOWN_USAGE
            else:
                self._total = total
                self._usage = d.DelegateUsage(total - self._baseline, d.REPORTED)
                self._emit(d.UsageEvent(self._usage))
        elif method == "item/agentMessage/delta":
            text = data.get("delta")
            if isinstance(text, str):
                self._emit(d.ProgressEvent(text))
        elif method.startswith("item/") and method not in {
            "item/commandExecution/outputDelta",
            "item/commandExecution/terminalInteraction",
            "item/fileChange/outputDelta",
            "item/mcpToolCall/progress",
            "item/plan/delta",
            "item/reasoning/summaryPartAdded",
            "item/reasoning/summaryTextDelta",
            "item/reasoning/textDelta",
        }:
            self._observation = d.OBSERVATION_FINAL_ONLY
            self._emit(d.ProgressEvent(f"Codex emitted an unclassified event: {method}"))
        return None

    def _item(self, item: dict[str, Any], *, completed: bool) -> None:
        ident, kind = item.get("id"), item.get("type")
        if not isinstance(ident, str) or not isinstance(kind, str):
            raise d.DelegationError("malformed Codex item evidence")
        with self._lock:
            if ident not in self._items and len(self._items) >= MAX_ITEMS:
                raise d.DelegationError("Codex item evidence exceeds its bound")
            self._items[ident] = item if kind == "fileChange" else {}
            if completed:
                self._unfinished.discard(ident)
            elif (
                kind
                not in ("agentMessage", "userMessage", "reasoning", "plan", "contextCompaction")
                and ident not in self._reported
            ):
                self._unfinished.add(ident)
        if not completed:
            if ident in self._unfinished:
                summary = item.get("command") if kind == "commandExecution" else kind
                self._emit(d.ProgressEvent(f"Codex started {kind}: {summary or kind}"))
            return
        if ident in self._reported or ident in self._calls:
            return
        self._reported.add(ident)
        if kind == "agentMessage":
            if item.get("phase") in (None, "final_answer"):
                self._summary = d.redact(item.get("text", ""), d.MAX_FINAL_TEXT)
            return
        if kind in ("userMessage", "reasoning", "plan", "contextCompaction"):
            return
        mapped = {
            "commandExecution": d.COMMAND,
            "fileChange": d.FILE_CHANGE,
            "dynamicToolCall": d.TOOL_CALL,
            "mcpToolCall": d.TOOL_CALL,
            "webSearch": d.WEB,
            "collabAgentToolCall": d.SUBAGENT,
            "subAgentActivity": d.SUBAGENT,
        }.get(kind, d.OTHER)
        if mapped == d.OTHER:
            self._observation = d.OBSERVATION_FINAL_ONLY
        summary = item.get("command") if mapped == d.COMMAND else kind
        status = item.get("status")
        outcome = (
            d.SUCCEEDED
            if status in (None, "completed")
            else d.ACTION_FAILED
            if status in ("failed", "declined")
            else d.OUTCOME_UNKNOWN
        )
        code = item.get("exitCode")
        if mapped == d.COMMAND and type(code) is int and code != 0:
            outcome = d.ACTION_FAILED
        self._emit(
            d.ActionEvent(
                mapped,
                kind,
                summary or kind,
                outcome,
                code if type(code) is int else None,
                ident,
                ident in self._allowed,
            )
        )

    def _finish_items(self) -> None:
        with self._lock:
            unfinished = len(self._unfinished)
            self._unfinished.clear()
        if unfinished:
            self._observation = d.OBSERVATION_FINAL_ONLY
            self._emit(
                d.ProgressEvent(
                    f"Codex reported {unfinished} started action(s) without completion evidence; "
                    "action consumption is unknown"
                )
            )

    def _thread_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "cwd": self.request.workspace,
            "modelProvider": "openai",
            "approvalPolicy": "on-request",
            "approvalsReviewer": "user",
            "sandbox": "workspace-write",
            "runtimeWorkspaceRoots": [self.request.workspace],
            "developerInstructions": self.request.authority,
            "config": _config(self._environment),
        }
        if self.request.variant:
            params["model"] = self.request.variant
        if self._record is None:
            params.update(
                ephemeral=False,
                environments=[],
                selectedCapabilityRoots=[],
                dynamicTools=[
                    {
                        "type": "function",
                        "name": cap.name,
                        "description": cap.description,
                        "inputSchema": dict(cap.input_schema),
                    }
                    for cap in self.request.capabilities
                ],
            )
        return params

    def _run(self) -> None:
        result: d.DelegationResult
        try:
            with tempfile.TemporaryDirectory(prefix="session-", dir=self._state) as work:
                environment = {
                    **self._environment,
                    "CODEX_HOME": str(self._home),
                    "HOME": work,
                    "TMPDIR": work,
                }
                launcher = _launcher(Path(work), environment)
                config = CodexConfig(
                    codex_bin=str(launcher),
                    cwd=self.request.workspace,
                    env=environment,
                    client_name="slimx_agent",
                    client_title="SlimX-Agent delegation",
                    client_version=__version__,
                    experimental_api=True,
                )
                self._client = self.agent._factory(config, self._approval)
                try:
                    result = self._drive(self._client)
                finally:
                    self._ready.set()
                    self._close_sdk()
        except Exception as exc:  # noqa: BLE001 - SDK failure becomes bounded evidence
            self._finish_guidance()
            self._finish_items()
            self._observation = d.OBSERVATION_FINAL_ONLY
            error = d.DelegateError(
                "codex_session_error", f"Codex session failed ({type(exc).__name__})"
            )
            self._emit(d.FailedEvent(error))
            result = d.DelegationResult(
                d.FAILED,
                error=error,
                summary=self._summary or error.message,
                usage=d.lower_bound(self._usage),
            )
        self._finish_guidance()
        self._finish_items()
        result = replace(
            result,
            session=self._thread_id or None,
            agent=AGENT_NAME,
            model=self._model,
            control=d.CONTROL_ESCALATIONS_ONLY,
            observation=self._observation,
        )
        if self._thread_id and not self._closing.is_set():
            try:
                token = uuid.uuid4().hex
                body = {"thread": self._thread_id, "binding": self._binding, "total": self._total}
                path = self._state / (token + ".json")
                with os.fdopen(
                    os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "w"
                ) as handle:
                    json.dump(body, handle, sort_keys=True)
                result = replace(result, resume_token=token)
            except OSError:
                result = replace(
                    result, resume_unavailable="the Codex scope binding could not be saved"
                )
        if self._lease is not None:
            os.close(self._lease)
            self._lease = None
        self._result = result
        self._done.set()
        self._ready.set()

    def _drive(self, client: SdkClient) -> d.DelegationResult:
        if self._closing.is_set():
            return d.DelegationResult(d.INTERRUPTED, summary="closed before startup")
        client.start()
        if self._closing.is_set():
            return d.DelegationResult(d.INTERRUPTED, summary="closed before initialization")
        metadata = _wire(client.initialize())
        version = (metadata.get("serverInfo") or {}).get("version")
        if version is None:
            version = str(metadata.get("userAgent", "")).split("/", 1)[-1].split(" ", 1)[0]
        if version != SUPPORTED_VERSION:
            raise d.DelegationUnsupported("Codex runtime version does not match the reviewed SDK")
        account = _wire(client.account_read({"refreshToken": False})).get("account")
        if not isinstance(account, dict) or account.get("type") != self.agent.auth_mode:
            raise d.DelegationUnsupported(
                "the prepared Codex home has no matching login; use Codex login separately"
            )
        if self._closing.is_set() or self._interrupting.is_set():
            return d.DelegationResult(d.INTERRUPTED, summary="interrupted before generation")
        response = _wire(
            client.thread_start(self._thread_params())
            if self._record is None
            else client.thread_resume(self._thread_id, self._thread_params())
        )
        sandbox = response.get("sandbox", {})
        if (
            response.get("approvalPolicy") != "on-request"
            or response.get("approvalsReviewer") != "user"
            or response.get("cwd") != self.request.workspace
            or response.get("modelProvider") != "openai"
            or sandbox.get("type") != "workspaceWrite"
            or sandbox.get("networkAccess") is not False
            or sandbox.get("excludeTmpdirEnvVar") is not True
            or sandbox.get("excludeSlashTmp") is not True
            or any(root != self.request.workspace for root in sandbox.get("writableRoots", []))
        ):
            raise d.DelegationUnsupported("Codex did not retain the requested authority settings")
        if self._record is not None and response["thread"]["id"] != self._thread_id:
            raise d.DelegationError("Codex resumed another thread")
        self._thread_id = response["thread"]["id"]
        self._model = response.get("model", self._model)
        self._emit(d.StartedEvent(self._thread_id, AGENT_NAME, SUPPORTED_VERSION, self._model))
        prompt = (
            self.request.objective + "\n\nDeliverables:\n" + "\n".join(self.request.deliverables)
        )
        for reference in self.request.context:
            prompt += f"\nContext reference: {reference.description}: {reference.ref}"
        if self._closing.is_set() or self._interrupting.is_set():
            return d.DelegationResult(d.INTERRUPTED, summary="interrupted before the turn")
        self._starting_turn = True
        started = _wire(
            client.turn_start(
                self._thread_id,
                prompt,
                {"outputSchema": self.request.output_schema, "environments": []},
            )
        )
        if self._turn_id and self._turn_id != started["turn"]["id"]:
            raise d.DelegationError("Codex started a different turn from its approval request")
        self._turn_id = started["turn"]["id"]
        self._starting_turn = False
        self._ready.set()
        if self._interrupting.is_set():
            self._commands.put(("interrupt", ""))
        while True:
            turn = self._notice(client.next_turn_notification(self._turn_id))
            if turn is not None:
                break
        self._finish_guidance()
        self._finish_items()
        status = turn.get("status")
        structured = None
        if status == "completed":
            if self.request.output_schema is not None:
                structured = d._json_copy(json.loads(self._summary))
                if schema_error(self.request.output_schema, structured, "output") is not None:
                    raise d.DelegationError("Codex output does not match the requested schema")
            self._emit(d.FinishedEvent(self._summary, structured))
            return d.DelegationResult(
                d.COMPLETED, summary=self._summary, usage=self._usage, structured_output=structured
            )
        if status == "interrupted":
            self._emit(d.InterruptedEvent("Codex turn interrupted"))
            return d.DelegationResult(
                d.INTERRUPTED, summary=self._summary, usage=d.lower_bound(self._usage)
            )
        error = d.DelegateError(
            "codex_turn_failed",
            d.redact(
                (turn.get("error") or {}).get("message", "Codex turn failed"), d.MAX_ERROR_TEXT
            ),
        )
        self._emit(d.FailedEvent(error))
        return d.DelegationResult(
            d.FAILED, summary=self._summary, usage=d.lower_bound(self._usage), error=error
        )
