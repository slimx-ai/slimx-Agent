"""A scripted external agent for delegation tests: no harness, no model, no network.

It plays a script in its own thread, the way a real adapter's session runs beside the host: it
emits events, asks the host's ``decide`` before an action when its capabilities say it can, edits
files in the workspace, calls host capabilities, waits for guidance or an interrupt, and can also
change a file without asking anyone (as a shell command would).
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from slimx_agent.delegation import (
    APPROVALS_PER_ACTION,
    COMPLETED,
    FAILED,
    FILE_CHANGE,
    INTERRUPTED,
    SUCCEEDED,
    TOOL_CALL,
    UNKNOWN_USAGE,
    ActionEvent,
    AgentCapabilities,
    CapabilityResult,
    DelegateAction,
    DelegateError,
    DelegateUsage,
    DelegationRequest,
    DelegationResult,
    FailedEvent,
    FinishedEvent,
    GuidanceRefused,
    InterruptedEvent,
    ProgressEvent,
    StartedEvent,
    UsageEvent,
)


@dataclass(frozen=True)
class Progress:
    text: str


@dataclass(frozen=True)
class Act:
    """Ask (when the agent can) and, if allowed, perform. A file change writes ``content`` to
    each written path, or deletes it when ``content`` is None."""

    action: DelegateAction
    content: str | None = "changed\n"
    emit_event: bool = True
    decided_claim: bool | None = None  # what the ActionEvent claims; None: the truth
    absolute: bool = True  # False: ask with the paths exactly as scripted (relative ones too)


@dataclass(frozen=True)
class Sneak:
    """Change a file without asking and without any event (as a shell command would)."""

    path: str
    content: str | None = "sneaked\n"


@dataclass(frozen=True)
class Effect:
    """Run ``effect(workspace)`` without asking anyone (as a command would)."""

    effect: Any


@dataclass(frozen=True)
class Call:
    capability: str
    arguments: Mapping[str, Any]


@dataclass(frozen=True)
class RawCall:
    """Call a host capability through ``invoke`` without asking first (a buggy adapter)."""

    capability: str
    arguments: Mapping[str, Any]


@dataclass(frozen=True)
class Emit:
    """Emit any event as it is (an adapter reporting whatever it likes)."""

    event: Any


@dataclass(frozen=True)
class Usage:
    usage: DelegateUsage


@dataclass(frozen=True)
class Block:
    """Wait until guidance arrives (then continue), an interrupt, or a close. ``linger`` is how
    long a stopped session takes to wind down."""

    ignore_stop: bool = False
    seconds: float = 30.0
    linger: float = 0.0


@dataclass(frozen=True)
class Finish:
    """Finish: the ``finished`` event, then ``teardown`` seconds of clean-up before the result
    is handed back (as an adapter's disconnect and reaping would take)."""

    text: str = "done"
    structured_output: Any = None
    teardown: float = 0.0


@dataclass(frozen=True)
class Fail:
    code: str = "execution_error"
    message: str = "it broke"


@dataclass
class FakeExternalAgent:
    script: list[object]
    capabilities: AgentCapabilities = field(
        default_factory=lambda: AgentCapabilities(
            guidance=True,
            interrupt=True,
            resume=True,
            approvals=APPROVALS_PER_ACTION,
            action_events=True,
            host_tools=True,
            structured_output=True,
        )
    )
    name: str = "fake"
    session_id: str = "fake-session-1"
    claimed_control: str | None = None
    claimed_observation: str | None = None
    start_error: Exception | None = None
    wait_error: Exception | None = None
    sessions: list[FakeSession] = field(default_factory=list)

    def start(self, request, decide, emit, *, environment, invoke):
        if self.start_error is not None:
            raise self.start_error
        session = FakeSession(self, request, decide, emit, dict(environment), invoke)
        self.sessions.append(session)
        session.thread.start()
        return session

    @property
    def session(self) -> FakeSession:
        return self.sessions[-1]


class FakeSession:
    def __init__(self, agent, request: DelegationRequest, decide, emit, environment, invoke):
        self.agent = agent
        self.request = request
        self.decide = decide
        self.emit = emit
        self.environment = environment
        self.invoke = invoke
        self.guidance: list[str] = []
        self.capability_results: list[CapabilityResult] = []
        self.decisions: list[object] = []
        self.interrupted = threading.Event()
        self.closed = threading.Event()
        self.condition = threading.Condition()
        self.consumed = 0  # guidance items a Block step has already woken on
        self.result: DelegationResult | None = None
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    # -- the session protocol ------------------------------------------------------------

    def send_guidance(self, text: str) -> None:
        if self.done.is_set():
            raise GuidanceRefused("the fake session has ended")
        with self.condition:
            self.guidance.append(text)
            self.condition.notify_all()

    def interrupt(self) -> None:
        with self.condition:
            self.interrupted.set()
            self.condition.notify_all()

    def close(self) -> None:
        with self.condition:
            self.closed.set()
            self.condition.notify_all()

    def _block(self, seconds: float) -> None:
        """Wait for one new guidance item, an interrupt or a close (or ``seconds``)."""
        with self.condition:
            self.condition.wait_for(
                lambda: (
                    len(self.guidance) > self.consumed
                    or self.interrupted.is_set()
                    or self.closed.is_set()
                ),
                timeout=seconds,
            )
            if len(self.guidance) > self.consumed:
                self.consumed += 1

    def wait(self, timeout: float | None = None) -> DelegationResult | None:
        if self.agent.wait_error is not None:
            raise self.agent.wait_error
        self.done.wait(timeout)
        return self.result

    # -- the script ----------------------------------------------------------------------

    def _path(self, path: str) -> str:
        return path if os.path.isabs(path) else os.path.join(self.request.workspace, path)

    def _write(self, path: str, content: str | None) -> None:
        full = self._path(path)
        if content is None:
            os.remove(full)
            return
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as handle:
            handle.write(content)

    def _finish(self, status: str, **kwargs: Any) -> None:
        caps = self.agent.capabilities
        self.result = DelegationResult(
            status,
            session=self.request.resume or self.agent.session_id,
            control=self.agent.claimed_control or caps.control_ceiling,
            observation=self.agent.claimed_observation or caps.observation_ceiling,
            **kwargs,
        )
        self.done.set()

    def _run(self) -> None:
        """Play the script; a step that raises ends the session as failed (a test bug then
        shows as a failed delegation instead of a session that never ends)."""
        try:
            self._play()
        except Exception as exc:  # noqa: BLE001
            if not self.done.is_set():
                self._finish(FAILED, summary=f"fake agent step raised {exc!r}")

    def _play(self) -> None:
        caps = self.agent.capabilities
        self.emit(
            StartedEvent(
                self.request.resume or self.agent.session_id,
                self.agent.name,
                "1.0",
                self.request.variant or "fake-model",
            )
        )
        usage = UNKNOWN_USAGE
        for step in self.agent.script:
            if isinstance(step, Progress):
                self.emit(ProgressEvent(step.text))
            elif isinstance(step, Act):
                allowed = True
                asked = caps.approvals == APPROVALS_PER_ACTION
                # Like a real harness at the workspace, it reports absolute paths.
                action = replace(
                    step.action,
                    reads=tuple(self._path(p) if p else p for p in step.action.reads),
                    writes=tuple(self._path(p) if p else p for p in step.action.writes),
                )
                if asked:
                    decision = self.decide(action if step.absolute else step.action)
                    self.decisions.append(decision)
                    allowed = decision.allowed
                if not allowed:
                    continue
                if step.action.kind == FILE_CHANGE:
                    for path in step.action.writes:
                        self._write(path, step.content)
                if step.emit_event:
                    claim = asked if step.decided_claim is None else step.decided_claim
                    self.emit(
                        ActionEvent(
                            step.action.kind,
                            step.action.tool,
                            step.action.describe(),
                            SUCCEEDED,
                            0,
                            step.action.action_id,
                            claim,
                        )
                    )
            elif isinstance(step, Sneak):
                self._write(step.path, step.content)
            elif isinstance(step, Effect):
                step.effect(self.request.workspace)
            elif isinstance(step, RawCall):
                self.capability_results.append(self.invoke(step.capability, step.arguments))
            elif isinstance(step, Emit):
                self.emit(step.event)
            elif isinstance(step, Call):
                action = DelegateAction(
                    TOOL_CALL,
                    f"mcp__host__{step.capability}",
                    f"call-{step.capability}",
                    capability=step.capability,
                    arguments=step.arguments,
                )
                decision = self.decide(action)
                self.decisions.append(decision)
                if decision.allowed:
                    self.capability_results.append(self.invoke(step.capability, step.arguments))
            elif isinstance(step, Usage):
                usage = step.usage
                self.emit(UsageEvent(step.usage))
            elif isinstance(step, Block):
                self._block(step.seconds)
                if step.ignore_stop:
                    self.closed.wait(step.seconds)
                    return  # never finishes: the runner must give up on it
                if self.interrupted.is_set() or self.closed.is_set():
                    time.sleep(step.linger)
                    self.emit(InterruptedEvent("interrupted by the host"))
                    self._finish(INTERRUPTED, summary="interrupted", usage=usage)
                    return
            elif isinstance(step, Finish):
                self.emit(FinishedEvent(step.text, step.structured_output))
                time.sleep(step.teardown)
                self._finish(
                    COMPLETED,
                    summary=step.text,
                    usage=usage,
                    structured_output=step.structured_output,
                )
                return
            elif isinstance(step, Fail):
                error = DelegateError(step.code, step.message)
                self.emit(FailedEvent(error))
                self._finish(FAILED, summary=step.message, error=error, usage=usage)
                return
        self._finish(COMPLETED, summary="script ended", usage=usage)
