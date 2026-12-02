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

``examples/local_runner.py`` in the source repository is an example of a host's runner for
disposable environments only (it runs commands on the machine with no isolation); it is not part
of this package.
"""

from __future__ import annotations

import ctypes
import shlex
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, Protocol

from slimx_agent.actions import (
    ActionDescriptor,
    ActionProfile,
    Idempotency,
    run_command_profile,
)
from slimx_agent.capabilities.base import Handler, ObservationSink, Pack, observe
from slimx_agent.capabilities.workspace import Workspace
from slimx_agent.contracts import BUILTIN_ACTIONS
from slimx_agent.mandate import Mandate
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
    ``not_applied`` why not. ``direct_changes``: workspace files that changed while the command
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
    direct, against the mandate (see the module docstring)."""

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


def _handler(
    workspace: Workspace,
    runner: CommandRunner,
    mandate_for: Callable[[Any], Mandate],
    sink: ObservationSink,
    remaining: Callable[[], float | None],
) -> Handler:
    def handle(context: Any, run: Any, step: Any, profile: Any, /) -> dict[str, Any] | None:
        arguments = getattr(step, "arguments", None)
        if not isinstance(arguments, Mapping):
            raise CommandRefused("the action carries no arguments")
        request = command_request(arguments)
        verdict = mandate_for(run).write_verdict
        result = run_bounded(runner, workspace, request, verdict, remaining=remaining)
        result = checked_result(request, result, verdict)
        return observe(
            sink,
            describe(request, result),
            exit_code=result.exit_code,
            timed_out=result.timed_out,
            changed=list(result.changed[:MAX_LISTED]),
            deleted=list(result.deleted[:MAX_LISTED]),
            applied=result.applied,
            **workspace_change(runner, result),
        )

    return handle


def pack(
    workspace: Workspace,
    runner: CommandRunner,
    mandate_for: Callable[[Any], Mandate],
    observations: ObservationSink,
    *,
    remaining: Callable[[], float | None] = lambda: None,
) -> Pack:
    """The command pack: ``run_command`` through ``runner``. ``mandate_for(run)`` returns the
    run's effective mandate, whose file rule decides which of a command's changes are kept.
    ``remaining()`` is what is left of the run's wall budget (it bounds the wait for the
    runner)."""
    descriptor = RUN_COMMAND if runs_isolated(runner) else UNISOLATED_RUN_COMMAND
    handler = _handler(workspace, runner, mandate_for, observations, remaining)
    return Pack((descriptor,), {"run_command": handler})


# Structured output references a decider may rely on: "workspace_changed" is "unknown" when
# what changed cannot be listed completely (a runner without isolation may change the workspace
# directly; a kept change listed only in part), else "listed" with the complete counts.
WORKSPACE_CHANGED: Final = "workspace_changed"


def workspace_change(runner: object, result: CommandResult) -> dict[str, Any]:
    """What a decider can know about how a command changed the workspace."""
    complete = len(result.changed) <= MAX_LISTED and len(result.deleted) <= MAX_LISTED
    if (
        not runs_isolated(runner)
        or not result.changes_listed
        or result.direct_changes
        or (result.applied and not complete)
    ):
        return {WORKSPACE_CHANGED: "unknown"}
    return {
        WORKSPACE_CHANGED: "listed",
        "changed_count": len(result.changed),
        "deleted_count": len(result.deleted),
    }


def runs_isolated(runner: object) -> bool:
    """Whether a runner declares itself an isolated runner (``isolated = True``). Anything else
    is treated as unisolated: its commands are never replay-safe and never admitted by ``*``."""
    return getattr(runner, "isolated", False) is True
