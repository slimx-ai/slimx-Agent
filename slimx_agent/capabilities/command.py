"""The command pack: ``run_command`` through a :class:`CommandRunner` port.

This package executes no command. It decides, governs and records them: the action's descriptor
is the contract's ``run_command`` (:data:`RUN_COMMAND`), whose effect class derives from its
arguments (``apply`` keeps the command's file changes, ``network: "fetch"`` is egress), and the
mandate decides it like any other action. A **host** runs it: the host supplies a
:class:`CommandRunner` that executes one :class:`CommandRequest` against the workspace and
reports a :class:`CommandResult`. The runner's obligations are listed on :class:`CommandRunner`;
the package cannot ensure them, and checks what it cheaply can (below).

What the runner attests is the host's to state, through the port, and the package takes it on
its word: choosing a trustworthy runner is the host's responsibility. A runner that is an
attested isolated runner says so with ``isolated = True``. Anything else is treated as
unisolated: the action is labelled "(no isolation)" (:data:`UNISOLATED_RUN_COMMAND`), its
outcome is never replayed, and a mandate's ``*`` (any command) never admits it. A runner may also
expose ``interrupted = True`` once the person interrupted a command it ran (and an
``interrupt()`` method the pack calls when the person interrupts the process while a command
runs); the reference host then stops the drive at the next boundary.

What the pack does for itself, whatever the runner: it checks the shape of what a runner
returns (a :class:`CommandResult` of the declared types, or a host fault); it clips the output
to :data:`MAX_OUTPUT_CHARS`; it waits for the runner no longer than the command's wall limit
plus :data:`RUNNER_GRACE_SECONDS` (or what remains of the run's wall budget, when less), after
which the outcome is unknown and the run pauses resumably; and it checks every path a runner
reports changed in the workspace (kept, or changed directly) against the mandate's write
verdict: a change there the mandate refuses (or changes kept without ``apply``) is a host fault
(:class:`RunnerContractViolation`) that fails the step loudly and is never treated as applied.

The bounded wait calls the runner on a thread of its own. A host whose runner enforces its own
deadline and must not be called from another thread (its ``run`` uses state bound to the
calling thread, such as a database session) builds the pack with ``bounded=False``: the runner
is then called inline (:func:`run_inline`), with no wait bound, no grace and no "runner busy"
state, and a runner that never returns hangs the drive (that deadline is the host's). Everything
else above still applies. It is the host's choice where it builds its pack, never the runner's,
the model's or the mandate's; the reference host always waits bounded.

``examples/local_runner.py`` in the source repository is an example of a host's runner for
disposable environments only (it runs commands on the machine with no isolation); it is not part
of this package.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import shlex
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, Protocol

from slimx_agent.actions import (
    ActionDescriptor,
    ActionProfile,
    EffectLevel,
    Idempotency,
    run_command_profile,
)
from slimx_agent.capabilities.base import Handler, ObservationSink, Pack, observe
from slimx_agent.capabilities.workspace import Workspace
from slimx_agent.contracts import BUILTIN_ACTIONS
from slimx_agent.mandate import Mandate
from slimx_agent.objective import (
    REPEAT_EXIT_REF,
    REPEAT_OF_REF,
    REPEAT_OUTPUT_REF,
    WORKSPACE_REF,  # the host's fingerprint after a command: which content a result is about
)
from slimx_agent.tools import StepExecutionError, StepOutcomeUnknown


def _run_command() -> ActionDescriptor:
    descriptor = BUILTIN_ACTIONS.get("run_command")
    assert descriptor is not None
    return descriptor


RUN_COMMAND: Final = _run_command()
DESCRIPTORS: Final = (RUN_COMMAND,)


def _unisolated_profile(arguments: Mapping[str, Any] | None) -> ActionProfile:
    """``run_command``'s profile on a runner that attests no isolation: the same level and
    claims, but never replay-safe, since the command may have changed anything it could reach."""
    return replace(run_command_profile(arguments), idempotency=Idempotency.MANUAL)


# ``run_command`` as the pack describes it when the host's runner attests no isolation: the label
# and description say so, and no outcome is ever replayed.
UNISOLATED_RUN_COMMAND: Final = replace(
    RUN_COMMAND,
    label="Run command (no isolation)",
    derive=_unisolated_profile,
    description="Run one command through the host's runner, which attests no isolation (the "
    "command may reach anything the runner can), from the workspace root or cwd. Give argv "
    "(preferred) or a command line. Without apply: true the command's file changes are "
    "discarded; with it they are kept when the mandate allows those files.",
)

DEFAULT_WALL_SECONDS: Final = 120
# The most file paths an observation lists (the rest are counted).
MAX_LISTED: Final = 50
# The most output kept from a command, whatever the runner returns (head and tail when longer).
MAX_OUTPUT_CHARS: Final = 64_000
# How much longer than a command's wall limit the pack waits for the runner to return.
RUNNER_GRACE_SECONDS: Final = 30
# How long the pack waits for a runner it asked to stop (the person interrupted the process).
INTERRUPT_GRACE_SECONDS: Final = 10
RUNNER_FAULT: Final = "host runner fault"


class CommandRefused(StepExecutionError):
    """The runner refused before running anything: nothing happened."""


class RunnerContractViolation(StepExecutionError):
    """The runner reported something the port forbids (a change the mandate refuses, kept or
    made in the workspace, or changes kept without ``apply``): a host fault. The step fails with
    a message that starts with :data:`RUNNER_FAULT`, and nothing the runner reported is treated
    as applied."""


@dataclass(frozen=True)
class CommandRequest:
    """One command as the runner executes it. ``shown`` is the command as the mandate judged it;
    ``argv`` is what runs (a command line runs as ``/bin/sh -c line``)."""

    argv: tuple[str, ...]
    shown: str
    cwd: str = "."
    env: Mapping[str, str] | None = None
    wall_seconds: int = DEFAULT_WALL_SECONDS
    apply: bool = False
    network: str = "none"


@dataclass(frozen=True)
class CommandResult:
    """What one command did. ``changed``/``deleted``: the files it created, changed or removed
    in its working copy; ``applied``: whether those changes were kept in the workspace, and
    ``not_applied`` why not. A partial apply lists only the kept paths with ``applied=True``,
    names the failure and remaining paths in ``not_applied``, and sets ``changes_listed=False``.
    ``direct_changes``: workspace files that changed while the command
    ran without going through its copy (a command on an unisolated runner can do that)."""

    exit_code: int | None
    timed_out: bool
    output: str
    output_bytes: int
    changed: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()
    applied: bool = False
    not_applied: str = ""
    direct_changes: tuple[str, ...] = ()
    # The output passed the runner's hard cap, so the runner stopped the command.
    output_overflow: bool = False
    # Whether ``changed``, ``deleted`` and ``direct_changes`` list every change the command made
    # to the workspace (False: the runner cannot tell, and says so).
    changes_listed: bool = True


class CommandRunner(Protocol):
    """Executes commands for the ``run_command`` handler: the host's side. A runner that is an
    attested isolated runner says so with a class attribute ``isolated = True``; without it the
    pack treats it as unisolated (:data:`UNISOLATED_RUN_COMMAND`).

    A runner MUST:

    - ask ``writes_allowed`` for every file before it keeps a change in the workspace, and keep
      nothing it refuses;
    - run a command without ``apply`` so that its changes are not kept (on a copy, for example);
    - stop a command at ``wall_seconds``;
    - bound the output it returns;
    - list every change it keeps in the workspace (``changed``, ``deleted``), and every change it
      sees made there directly (``direct_changes``), or report ``changes_listed=False``;
    - return a :class:`CommandResult` whose fields have the declared types (each change list a
      list or tuple of paths).

    The package cannot ensure any of these. It checks the result's shape, clips the output,
    bounds how long it waits, and checks every change reported in the workspace, kept or
    direct, against the mandate (see the module docstring).

    By default ``run`` is called on a thread of the pack's own, which it stops waiting for
    after the command's wall limit plus :data:`RUNNER_GRACE_SECONDS`; the call then goes on
    unwatched beside the drive. A host that builds the pack with ``bounded=False`` has ``run``
    called inline, on the drive's thread, and takes on what the bound did: a ``run`` that never
    returns hangs the drive, so the runner (or the host around it) must enforce its own
    deadline."""

    def run(
        self,
        workspace: Workspace,
        request: CommandRequest,
        *,
        writes_allowed: Callable[[Sequence[str]], str | None],
    ) -> CommandResult: ...


def make_process_undumpable() -> bool:
    """Mark this process non-dumpable (Linux ``PR_SET_DUMPABLE`` 0): its ``/proc`` entries,
    ``environ`` among them, become unreadable to other processes of the same user, so a command
    a host runner starts cannot read this process's environment (a provider key) through
    ``/proc/$PPID/environ``. It also stops core dumps and debuggers attaching. Whether it took
    effect; elsewhere a no-op. It is not a security boundary."""
    if not sys.platform.startswith("linux"):
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    return int(libc.prctl(4, 0, 0, 0, 0)) == 0  # PR_SET_DUMPABLE = 4


def command_request(arguments: Mapping[str, Any]) -> CommandRequest:
    """The request for ``run_command`` arguments the policy already checked."""
    argv = arguments.get("argv")
    if isinstance(argv, list) and argv:
        parts = tuple(str(part) for part in argv)
        shown = shlex.join(parts)
    else:
        shown = str(arguments.get("command") or "")
        parts = ("/bin/sh", "-c", shown)
    env = arguments.get("env")
    return CommandRequest(
        argv=parts,
        shown=shown,
        cwd=str(arguments.get("cwd") or "."),
        env=dict(env) if isinstance(env, Mapping) else None,
        wall_seconds=int(arguments.get("wall_seconds") or DEFAULT_WALL_SECONDS),
        apply=arguments.get("apply") is True,
        network=str(arguments.get("network") or "none"),
    )


# --------------------------------------------------------------------------- the handler


def _listed(paths: Sequence[str]) -> str:
    shown = ", ".join(paths[:MAX_LISTED])
    return shown + (f" (+{len(paths) - MAX_LISTED} more)" if len(paths) > MAX_LISTED else "")


def describe(request: CommandRequest, result: CommandResult) -> str:
    """The observation text for one command."""
    where = "" if request.cwd == "." else f"   (in {request.cwd})"
    lines = [f"$ {request.shown}{where}"]
    if result.timed_out:
        lines.append(f"timed out after {request.wall_seconds} s; the runner stopped it")
    elif result.output_overflow:
        lines.append(
            f"stopped: its output passed {result.output_bytes} bytes, the runner's cap; the "
            "runner stopped it"
        )
    else:
        lines.append(f"exit code: {result.exit_code}")
    if result.changed or result.deleted:
        if result.applied:
            state = "kept in the workspace"
            if result.not_applied:
                state += f" in part; {result.not_applied}"
        elif not request.apply:
            state = "discarded (run with apply: true to keep changes)"
        else:
            state = f"not kept: {result.not_applied}"
        if result.changed:
            lines.append(f"files changed: {_listed(result.changed)}")
        if result.deleted:
            lines.append(f"files deleted: {_listed(result.deleted)}")
        lines.append(f"changes {state}")
    if result.direct_changes:
        lines.append(
            "warning: workspace files changed while the command ran, outside its copy: "
            + _listed(result.direct_changes)
        )
    lines.append(f"--- output ({result.output_bytes} bytes) ---")
    lines.append(result.output.rstrip("\n") or "(no output)")
    return "\n".join(lines)


# Runners with a call the pack stopped waiting for, by identity, with the event set when that
# call returns: no other command goes through such a runner in this process meanwhile.
_IN_FLIGHT: dict[int, tuple[object, threading.Event]] = {}
_IN_FLIGHT_LOCK = threading.Lock()


def _wait(done: threading.Event, seconds: float) -> bool:
    return done.wait(seconds)


def run_bounded(
    runner: CommandRunner,
    workspace: Workspace,
    request: CommandRequest,
    writes_allowed: Callable[[Sequence[str]], str | None],
    *,
    remaining: Callable[[], float | None] = lambda: None,
) -> CommandResult:
    """Ask ``runner`` to run ``request``, waiting no longer than the command's wall limit plus
    :data:`RUNNER_GRACE_SECONDS`, or what ``remaining()`` says is left of the run's wall budget
    when that is less. A runner that does not return by then leaves the outcome unknown
    (:class:`~slimx_agent.tools.StepOutcomeUnknown`: the run pauses resumably); its call is not
    cancelled (the package cannot), so no other command goes through that runner in this process
    until it returns. When the person interrupts the process while a command runs, the pack asks
    the runner to stop (its ``interrupt()``, when it has one) and waits briefly for it."""
    seconds = float(request.wall_seconds + RUNNER_GRACE_SECONDS)
    left = remaining()
    if left is not None:
        seconds = min(seconds, max(left, 0.0))
    key = id(runner)
    with _IN_FLIGHT_LOCK:
        held = _IN_FLIGHT.get(key)
        if held is not None and held[0] is runner and not held[1].is_set():
            raise CommandRefused(
                "the host's runner has not yet returned from an earlier command the run stopped "
                "waiting for; no command is run through it in this process (resume in a new one)"
            )
        _IN_FLIGHT.pop(key, None)
    outcome: dict[str, Any] = {}
    done = threading.Event()

    def call() -> None:
        try:
            outcome["result"] = runner.run(workspace, request, writes_allowed=writes_allowed)
        except BaseException as exc:  # noqa: BLE001 - handed to the waiting thread
            outcome["error"] = exc
        finally:
            done.set()

    threading.Thread(target=call, name="slimx-agent-runner-call", daemon=True).start()
    try:
        finished = _wait(done, seconds)
    except KeyboardInterrupt:
        stop = getattr(runner, "interrupt", None)
        if not callable(stop):
            raise
        stop()
        # The step settles with whatever the runner reports; the host stops the drive after.
        try:
            setattr(runner, "interrupted", True)  # noqa: B010 - the port's own attribute
        except AttributeError:
            raise KeyboardInterrupt from None
        finished = _wait(done, INTERRUPT_GRACE_SECONDS)
    if not finished:
        with _IN_FLIGHT_LOCK:
            _IN_FLIGHT[key] = (runner, done)
        raise StepOutcomeUnknown(
            f"the host's runner did not return within {seconds:.0f} s (the command's wall limit "
            f"plus {RUNNER_GRACE_SECONDS} s, or what remained of the run's wall budget); the "
            "command may still be running and may still change the workspace"
        )
    if "error" in outcome:
        raise outcome["error"]
    result: CommandResult = outcome["result"]
    return result


def run_inline(
    runner: CommandRunner,
    workspace: Workspace,
    request: CommandRequest,
    writes_allowed: Callable[[Sequence[str]], str | None],
) -> CommandResult:
    """Ask ``runner`` to run ``request`` on the calling thread, waiting as long as it takes: for
    a host whose runner enforces its own deadline and must not be called from another thread
    (the pack's ``bounded=False``). No thread, no wait bound, no grace, no "runner busy" state:
    a runner that never returns hangs the drive, and that deadline is the host's.

    When the person interrupts the process while it runs, the interrupt arrives inside the
    runner's ``run`` and ends it there, so no result comes back; the pack still asks the runner
    to stop (its ``interrupt()``, when it has one, so it can end what it started elsewhere),
    marks it ``interrupted`` when it can, and lets the interrupt go on: the step is left in
    progress, an unknown outcome a member settles."""
    try:
        return runner.run(workspace, request, writes_allowed=writes_allowed)
    except KeyboardInterrupt:
        stop = getattr(runner, "interrupt", None)
        if callable(stop):
            try:
                stop()
                setattr(runner, "interrupted", True)  # noqa: B010 - the port's own attribute
            except Exception:  # noqa: BLE001, S110 - the person's interrupt goes on regardless
                pass
        raise


# The shape of a CommandResult, checked before anything in it is used.
_TEXT_FIELDS: Final = ("output", "not_applied")
_FLAG_FIELDS: Final = ("timed_out", "applied", "output_overflow", "changes_listed")
_PATH_LIST_FIELDS: Final = ("changed", "deleted", "direct_changes")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _shape_problem(result: object) -> str | None:
    """What is wrong with the shape of what a runner returned (``None``: nothing). Only types
    are named, never the values."""
    if not isinstance(result, CommandResult):
        return f"it returned {type(result).__name__}, not a CommandResult"
    if result.exit_code is not None and not _is_int(result.exit_code):
        return f"exit_code is {type(result.exit_code).__name__}, not an int or None"
    if not _is_int(result.output_bytes):
        return f"output_bytes is {type(result.output_bytes).__name__}, not an int"
    for name in _TEXT_FIELDS:
        value = getattr(result, name)
        if not isinstance(value, str):
            return f"{name} is {type(value).__name__}, not text"
    for name in _FLAG_FIELDS:
        value = getattr(result, name)
        if not isinstance(value, bool):
            return f"{name} is {type(value).__name__}, not a bool"
    for name in _PATH_LIST_FIELDS:
        value = getattr(result, name)
        if not isinstance(value, (list, tuple)):
            return f"{name} is {type(value).__name__}, not a list or tuple of paths"
        wrong = [type(item).__name__ for item in value if not isinstance(item, str)]
        if wrong:
            return f"{name} holds a {wrong[0]}, not a path"
    return None


def checked_result(
    request: CommandRequest,
    result: CommandResult,
    writes_allowed: Callable[[Sequence[str]], str | None],
) -> CommandResult:
    """``result`` with its output clipped to :data:`MAX_OUTPUT_CHARS`, after checking it. First
    its shape: a :class:`CommandResult` whose text fields are ``str``, whose change lists are
    lists or tuples of ``str`` (never a ``str``), whose numbers are ``int`` (not ``bool``) and
    whose flags are ``bool``. Then every change the runner reports in the workspace: changes
    kept without ``apply``, or a kept or direct change to a path the mandate's write verdict
    refuses. Anything wrong is a host fault (:class:`RunnerContractViolation`), never an unknown
    outcome and never a partial check."""
    problem = _shape_problem(result)
    if problem is not None:
        raise RunnerContractViolation(
            f"{RUNNER_FAULT}: the runner returned a malformed result ({problem}); nothing it "
            "reported is treated as applied. Inspect the workspace"
        )
    result = replace(
        result,
        changed=tuple(result.changed),
        deleted=tuple(result.deleted),
        direct_changes=tuple(result.direct_changes),
    )

    def refused(paths: Sequence[str]) -> list[str]:
        return [
            f"{path} ({reason})" for path in paths if (reason := writes_allowed([path])) is not None
        ]

    if result.applied and not request.apply:
        raise RunnerContractViolation(
            f"{RUNNER_FAULT}: the runner kept a command's changes although the action did not "
            "ask for apply; nothing it reported is treated as applied. Inspect the workspace"
        )
    kept = refused((*result.changed, *result.deleted)) if result.applied else []
    if kept:
        raise RunnerContractViolation(
            f"{RUNNER_FAULT}: the runner kept changes the mandate refuses: {_listed(kept)}; "
            "nothing it reported is treated as applied. Inspect the workspace"
        )
    direct = refused(result.direct_changes)
    if direct:
        raise RunnerContractViolation(
            f"{RUNNER_FAULT}: files the mandate refuses changed in the workspace while the "
            f"command ran, outside its copy: {_listed(direct)}; nothing it reported is treated "
            "as applied. Inspect the workspace"
        )
    if len(result.output) > MAX_OUTPUT_CHARS:
        half = MAX_OUTPUT_CHARS // 2
        omitted = len(result.output) - 2 * half
        output = (
            f"{result.output[:half]}\n[... {omitted} characters of output omitted ...]\n"
            f"{result.output[-half:]}"
        )
        result = replace(result, output=output)
    return result


@dataclass(frozen=True)
class _Run:
    """What a run that changed nothing leaves for recognising its repeats: never its output."""

    fingerprint: str
    step_id: str
    exit_code: int | None
    output: str  # a digest of the output and its size, to say whether a repeat's differs
    cut: bool  # only part of the output was captured (by the runner or the pack's clip)


def _reports_change(result: CommandResult) -> bool:
    """Whether a command's report says it changed the workspace, or cannot say it did not: a
    change kept, a change made directly, or a report that is not complete."""
    kept = result.applied and bool(result.changed or result.deleted)
    return kept or bool(result.direct_changes) or not result.changes_listed


def _output_digest(result: CommandResult) -> str:
    digest = hashlib.sha256(result.output.encode("utf-8", "surrogatepass")).hexdigest()
    return f"{result.output_bytes}:{digest}"


def _output_cut(raw: CommandResult) -> bool:
    """Whether only part of a command's output was captured: the runner kept less than it saw
    (its reported size differs from what it returned), or the pack clips it."""
    captured = len(raw.output.encode("utf-8", "surrogatepass"))
    return captured != raw.output_bytes or len(raw.output) > MAX_OUTPUT_CHARS


def _compared(earlier: _Run, digest: str, cut: bool) -> str:
    """``identical`` only when both outputs were captured whole and are equal; ``different``
    when what was captured differs; ``unknown`` when either was cut and the captured parts are
    equal (the parts not captured may differ)."""
    if earlier.output != digest:
        return "different"
    return "unknown" if cut or earlier.cut else "identical"


class CommandRepeats:
    """Recognises a command that repeats an identical earlier one on a workspace that has not
    changed since, for the stall rule only: every command that is dispatched runs, and no
    earlier result is given in its place.

    ``fingerprint()`` is a digest of the workspace the host computes itself (the reference
    host's bounded workspace fingerprint), never the runner's word. A run is a **repeat** of an
    earlier run when both ran the identical request (the same argv, working directory,
    environment, ``apply`` and wall limit, under the same mandate), both started on the same
    fingerprint, and both left it as it was with a complete report that names no change. The
    repeat's output references name the earlier step (:data:`REPEAT_OF_REF`), its exit code
    (:data:`REPEAT_EXIT_REF`) and whether the output is ``identical``, ``different`` or
    ``unknown`` (either was cut and the captured parts are equal: :data:`REPEAT_OUTPUT_REF`);
    the engine leaves a repeat out of the progress signature, so
    it counts as no progress whatever it printed (a command whose result depends on something
    outside the workspace stalls on an unchanged workspace, after one reflection turn).

    The report is the first authority, the fingerprint the second: only a run that ran to its
    end (not timed out, not stopped at its output cap) with a complete report naming no change
    and an unchanged fingerprint can be repeated, and everything is forgotten whenever an action
    reports or may make a change (a command that reports one or fails, and every handler passed
    through :meth:`guard`: the reference host's writes and edits), so a command after a change
    is never a repeat of one before it. A command with egress (``network`` other than ``none``)
    is never a repeat. When the fingerprint cannot be taken (the workspace is larger than its
    bound, or it fails), recognition is off for the rest of the run: the outcome comparison of
    the progress signature alone applies."""

    def __init__(self, fingerprint: Callable[[], str]) -> None:
        self._fingerprint = fingerprint
        self._runs: dict[str, _Run] = {}
        self.off = False

    def fingerprint(self) -> str | None:
        """The workspace's fingerprint now (``None`` when recognition is off)."""
        if self.off:
            return None
        try:
            return self._fingerprint()
        except Exception:  # noqa: BLE001 - no fingerprint: nothing is recognised from now on
            self.off = True
            self._runs.clear()
            return None

    def forget(self) -> None:
        """Forget every earlier run (an action reported or may have made a change)."""
        self._runs.clear()

    def guard(self, pack: Pack) -> Pack:
        """``pack`` with every handler that may change the world (any action not fixed at L0)
        forgetting every earlier run once it has run, whatever its outcome."""
        handlers = dict(pack.handlers)
        for descriptor in pack.descriptors:
            fixed_read = descriptor.level == EffectLevel.L0 and descriptor.derive is None
            if descriptor.name in handlers and not fixed_read:
                handlers[descriptor.name] = self._forgetting(handlers[descriptor.name])
        return Pack(pack.descriptors, handlers)

    def _forgetting(self, handler: Handler) -> Handler:
        def handle(context: Any, run: Any, step: Any, profile: Any, /) -> dict[str, Any] | None:
            try:
                return handler(context, run, step, profile)
            finally:
                self.forget()

        return handle

    @staticmethod
    def _key(request: CommandRequest, scope: str) -> str | None:
        if request.network != "none":
            return None
        return json.dumps(
            [
                list(request.argv),
                request.cwd,
                sorted((request.env or {}).items()),
                request.apply,
                request.wall_seconds,
                scope,
            ]
        )

    def earlier(
        self, request: CommandRequest, fingerprint: str | None, scope: str = ""
    ) -> _Run | None:
        """The earlier run of ``request`` under ``scope`` (the mandate's digest) that started
        on a workspace with ``fingerprint`` and left it so, if any."""
        key = self._key(request, scope)
        earlier = self._runs.get(key) if key is not None and fingerprint else None
        return earlier if earlier is not None and earlier.fingerprint == fingerprint else None

    def record(
        self,
        request: CommandRequest,
        result: CommandResult,
        before: str | None,
        after: str | None,
        step_id: str,
        scope: str = "",
        cut: bool = False,
    ) -> bool:
        """Record a run (the latest of its request) when it changed nothing; forget everything
        when its report names a change. Whether it changed nothing (complete report naming no
        change, an unchanged fingerprint, run to its end)."""
        if _reports_change(result):
            self.forget()
            return False
        key = self._key(request, scope)
        unchanged = bool(before) and before == after
        if key is None or not unchanged or result.timed_out or result.output_overflow:
            self._runs.pop(key or "", None)
            return False
        assert after is not None
        self._runs[key] = _Run(after, step_id, result.exit_code, _output_digest(result), cut)
        return True


def command_refs(result: CommandResult) -> dict[str, Any]:
    """The output references of one command: exit code, the changes it reported (bounded) and
    whether they were kept, and what is known about the workspace (:func:`workspace_change`)."""
    return {
        "exit_code": result.exit_code,
        "timed_out": result.timed_out,
        "changed": list(result.changed[:MAX_LISTED]),
        "deleted": list(result.deleted[:MAX_LISTED]),
        "direct": list(result.direct_changes[:MAX_LISTED]),
        "applied": result.applied,
        **workspace_change(result),
    }


def run_observed(
    runner: CommandRunner,
    workspace: Workspace,
    request: CommandRequest,
    writes_allowed: Callable[[Sequence[str]], str | None],
    sink: ObservationSink,
    step: Any,
    *,
    remaining: Callable[[], float | None],
    repeats: CommandRepeats | None,
    bounded: bool = True,
    scope: str = "",
) -> dict[str, Any]:
    """Run ``request`` through ``runner`` (bounded, or inline when not ``bounded``: see
    :func:`run_inline`; checked either way) and record what it observed. The command always
    runs. With ``repeats``, the workspace's fingerprint after it is recorded too, and a run
    that repeats an identical earlier one under the same ``scope`` (the mandate's digest) on an
    unchanged workspace says so in its output references (:class:`CommandRepeats`). A command
    that fails to give a checked result makes every earlier run forgotten, as does one whose
    report names a change."""
    before = repeats.fingerprint() if repeats is not None else None
    earlier = repeats.earlier(request, before, scope) if repeats is not None else None
    try:
        if bounded:
            raw = run_bounded(runner, workspace, request, writes_allowed, remaining=remaining)
        else:
            raw = run_inline(runner, workspace, request, writes_allowed)
        result = checked_result(request, raw, writes_allowed)
    except BaseException:
        if repeats is not None:
            repeats.forget()  # what the command did is not known
        raise
    refs = command_refs(result)
    after = repeats.fingerprint() if repeats is not None else None
    if after:
        refs[WORKSPACE_REF] = after
    if repeats is not None:
        cut = _output_cut(raw)  # the shape check passed: its fields have their types
        step_id = str(getattr(step, "id", ""))
        unchanged = repeats.record(request, result, before, after, step_id, scope, cut)
        if earlier is not None and unchanged:
            refs[REPEAT_OF_REF] = earlier.step_id
            refs[REPEAT_EXIT_REF] = earlier.exit_code
            refs[REPEAT_OUTPUT_REF] = _compared(earlier, _output_digest(result), cut)
    return observe(sink, describe(request, result), **refs)


def _handler(
    workspace: Workspace,
    runner: CommandRunner,
    mandate_for: Callable[[Any], Mandate],
    sink: ObservationSink,
    remaining: Callable[[], float | None],
    repeats: CommandRepeats | None,
    bounded: bool,
) -> Handler:
    def handle(context: Any, run: Any, step: Any, profile: Any, /) -> dict[str, Any] | None:
        arguments = getattr(step, "arguments", None)
        if not isinstance(arguments, Mapping):
            raise CommandRefused("the action carries no arguments")
        request = command_request(arguments)
        mandate = mandate_for(run)
        return run_observed(
            runner,
            workspace,
            request,
            mandate.write_verdict,
            sink,
            step,
            remaining=remaining,
            repeats=repeats,
            bounded=bounded,
            scope=mandate.digest() if repeats is not None else "",
        )

    return handle


def pack(
    workspace: Workspace,
    runner: CommandRunner,
    mandate_for: Callable[[Any], Mandate],
    observations: ObservationSink,
    *,
    remaining: Callable[[], float | None] = lambda: None,
    repeats: CommandRepeats | None = None,
    bounded: bool = True,
) -> Pack:
    """The command pack: ``run_command`` through ``runner``. ``mandate_for(run)`` returns the
    run's effective mandate, whose file rule decides which of a command's changes are kept.
    ``remaining()`` is what is left of the run's wall budget (it bounds the wait for the
    runner). Every command dispatched to the pack runs. With ``repeats``, a run that repeats an
    identical earlier one
    on an unchanged workspace says so, and counts as no progress (:class:`CommandRepeats`).

    ``bounded`` (default ``True``): the runner is called on a thread of the pack's own and
    waited for no longer than the command's wall limit plus :data:`RUNNER_GRACE_SECONDS` (or
    ``remaining()``), as :func:`run_bounded` says. ``False`` is for a host whose runner enforces
    its own deadline and must be called on the drive's thread (:func:`run_inline`): no thread,
    no wait bound (``remaining`` is not used), no grace and no "runner busy" state, and a runner
    that never returns hangs the drive. The shape check, the clipping, the check of every
    reported change against the mandate and the interrupt stay. It is the host's decision,
    stated here; nothing a model, a mandate or the runner says changes it."""
    descriptor = RUN_COMMAND if runs_isolated(runner) else UNISOLATED_RUN_COMMAND
    handler = _handler(workspace, runner, mandate_for, observations, remaining, repeats, bounded)
    return Pack((descriptor,), {"run_command": handler})


# Structured output references a decider may rely on: "workspace_changed" is "listed" when the
# runner's report of what the command changed in the workspace is complete (with the counts),
# "unknown" otherwise. It follows the report, never what the runner attests.
WORKSPACE_CHANGED: Final = "workspace_changed"


def workspace_change(result: CommandResult) -> dict[str, Any]:
    """What a decider can know about how a command changed the workspace, from the runner's
    report: ``listed`` when the report is complete (``changes_listed``, and no list cut at
    :data:`MAX_LISTED`), with the number of files the command changed there: its changes when
    they were kept (``changed_count``, ``deleted_count``; 0 when they were discarded) and the
    changes made directly (``direct_count``). ``unknown`` otherwise. Whether the runner isolates
    is a different question: a command that ran on a copy and kept nothing changed nothing,
    whoever ran it. A runner that under-reports cannot be detected here."""
    lists = (result.changed, result.deleted, result.direct_changes)
    if not result.changes_listed or any(len(paths) > MAX_LISTED for paths in lists):
        return {WORKSPACE_CHANGED: "unknown"}
    return {
        WORKSPACE_CHANGED: "listed",
        "changed_count": len(result.changed) if result.applied else 0,
        "deleted_count": len(result.deleted) if result.applied else 0,
        "direct_count": len(result.direct_changes),
    }


def runs_isolated(runner: object) -> bool:
    """Whether a runner declares itself an isolated runner (``isolated = True``). Anything else
    is treated as unisolated: its commands are never replay-safe and never admitted by ``*``."""
    return getattr(runner, "isolated", False) is True
