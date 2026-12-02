"""The command pack: ``run_command`` through a :class:`CommandRunner` port.

This package executes no command. It decides, governs and records them: the action's descriptor
is the contract's ``run_command`` (:data:`RUN_COMMAND`), whose effect class derives from its
arguments (``apply`` keeps the command's file changes, ``network: "fetch"`` is egress), and the
mandate decides it like any other action. A **host** runs it: the host supplies a
:class:`CommandRunner` that executes one :class:`CommandRequest` against the workspace and
reports a :class:`CommandResult`. Before it keeps any file the command changed, the runner asks
``writes_allowed`` (the pack passes the effective mandate's
:meth:`~slimx_agent.mandate.Mandate.write_verdict`), so the mandate's file rule decides what is
kept wherever the command ran.

What the runner attests is the host's to state, through the port. A runner that is an attested
isolated runner says so with ``isolated = True``. Anything else is treated as unisolated: the
action is labelled "(no isolation)" (:data:`UNISOLATED_RUN_COMMAND`), its outcome is never
replayed, and a mandate's ``*`` (any command) never admits it. A runner may also expose
``interrupted = True`` once the person interrupted a command it ran; the reference host then
stops the drive at the next boundary.

``examples/local_runner.py`` in the source repository is an example of a host's runner for
disposable environments only (it runs commands on the machine with no isolation); it is not part
of this package.
"""

from __future__ import annotations

import ctypes
import shlex
import sys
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
from slimx_agent.tools import StepExecutionError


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


class CommandRefused(StepExecutionError):
    """The runner refused before running anything: nothing happened."""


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


class CommandRunner(Protocol):
    """Executes commands for the ``run_command`` handler: the host's side. A runner that is an
    attested isolated runner says so with a class attribute ``isolated = True``; without it the
    pack treats it as unisolated (:data:`UNISOLATED_RUN_COMMAND`)."""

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


def _handler(
    workspace: Workspace,
    runner: CommandRunner,
    mandate_for: Callable[[Any], Mandate],
    sink: ObservationSink,
) -> Handler:
    def handle(context: Any, run: Any, step: Any, profile: Any, /) -> dict[str, Any] | None:
        arguments = getattr(step, "arguments", None)
        if not isinstance(arguments, Mapping):
            raise CommandRefused("the action carries no arguments")
        request = command_request(arguments)
        mandate = mandate_for(run)
        result = runner.run(workspace, request, writes_allowed=mandate.write_verdict)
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
) -> Pack:
    """The command pack: ``run_command`` through ``runner``. ``mandate_for(run)`` returns the
    run's effective mandate, whose file rule decides which of a command's changes are kept."""
    descriptor = RUN_COMMAND if runs_isolated(runner) else UNISOLATED_RUN_COMMAND
    return Pack(
        (descriptor,), {"run_command": _handler(workspace, runner, mandate_for, observations)}
    )


# Structured output references a decider may rely on: "workspace_changed" is "unknown" when
# what changed cannot be listed completely (a runner without isolation may change the workspace
# directly; a kept change listed only in part), else "listed" with the complete counts.
WORKSPACE_CHANGED: Final = "workspace_changed"


def workspace_change(runner: object, result: CommandResult) -> dict[str, Any]:
    """What a decider can know about how a command changed the workspace."""
    complete = len(result.changed) <= MAX_LISTED and len(result.deleted) <= MAX_LISTED
    if not runs_isolated(runner) or result.direct_changes or (result.applied and not complete):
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
