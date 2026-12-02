"""The command pack: ``run_command`` through a :class:`CommandRunner` port.

The action's descriptor is the contract's ``run_command`` (:data:`RUN_COMMAND`): its effect class
derives from its arguments (``apply`` keeps the command's file changes, ``network: "fetch"`` is
egress), and the mandate decides it like any other action. The pack adds the handler and the
runner port. A runner executes one :class:`CommandRequest` against the workspace and reports a
:class:`CommandResult`; before it keeps any file the command changed it asks ``writes_allowed``
(the host passes the effective mandate's :meth:`~slimx_agent.mandate.Mandate.write_verdict`).

:class:`UnisolatedLocalRunner` is the one runner shipped here. It runs commands **on this
machine, as this user, with no isolation**: a command can read and write anything this user can,
and reach the network whatever ``network`` says. It runs each command in a temporary copy of the
workspace and copies back only the changes the mandate allows, but that copy is a convenience,
not a sandbox. It refuses to exist unless constructed with ``unisolated_host_commands=True``.
What it does guarantee: an explicit minimal environment (never this process's), refused
credential and loader variables, a working directory inside the workspace copy, a wall-clock
limit that kills the whole process group, output read as it streams (head and tail kept in
memory, never written to a file) with the process group killed past a hard cap
(:data:`MAX_STREAMED_OUTPUT_BYTES`), and no automatic replay of a command whose outcome was lost.

Limits it does **not** close, stated plainly:

- A command that starts its own session (``setsid``, a daemon) leaves the process group and
  outlives the kill.
- A command can read any file this user can, and, unless the host process made itself
  non-dumpable (:func:`make_process_undumpable`, which the ``slimx-agent`` command line does
  before any command runs), that process's environment through ``/proc/$PPID/environ``.
- A finish check (``--check``) executes the workspace's tests, which the agent may have written:
  it verifies the work only as far as those tests are trustworthy. Protect them
  (``--protect 'tests/**'``) when that matters.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import re
import selectors
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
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
from slimx_agent.mandate import Mandate, reason_text
from slimx_agent.tools import StepExecutionError


def _run_command() -> ActionDescriptor:
    descriptor = BUILTIN_ACTIONS.get("run_command")
    assert descriptor is not None
    return descriptor


RUN_COMMAND: Final = _run_command()
DESCRIPTORS: Final = (RUN_COMMAND,)


def _unisolated_profile(arguments: Mapping[str, Any] | None) -> ActionProfile:
    """``run_command``'s profile on a runner without isolation: the same level and claims, but
    never replay-safe, since the command may have changed anything on the machine."""
    return replace(run_command_profile(arguments), idempotency=Idempotency.MANUAL)


# ``run_command`` as the pack describes it when its runner is not isolated (the reference host's
# UnisolatedLocalRunner): the label and description say so, and no outcome is ever replayed.
UNISOLATED_RUN_COMMAND: Final = replace(
    RUN_COMMAND,
    label="Run command (no isolation)",
    derive=_unisolated_profile,
    description="Run one command on this machine, as this user, with no isolation, from the "
    "workspace root or cwd (inside a temporary copy of the workspace). Give argv (preferred) or "
    "a command line. Without apply: true the command's file changes are discarded; with it they "
    "are kept when the mandate allows those files.",
)

DEFAULT_WALL_SECONDS: Final = 120
# Output kept per command (head and tail when longer).
MAX_OUTPUT_BYTES: Final = 64_000
# Output a command may produce before its process group is killed (it is streamed, never stored).
MAX_STREAMED_OUTPUT_BYTES: Final = 16_000_000
# Largest file a command's change may write back into the workspace.
MAX_APPLIED_FILE_BYTES: Final = 50_000_000
MAX_WORKSPACE_FILES: Final = 20_000
MAX_WORKSPACE_BYTES: Final = 512_000_000
MAX_LISTED: Final = 50

# Variables a command's ``env`` may never set: the loader and interpreter hooks that make a
# variable run code, the runner's own, and anything named like a credential.
_FORBIDDEN_NAMES: Final = frozenset(
    {
        "PATH",
        "HOME",
        "TMPDIR",
        "SHELL",
        "BASH_ENV",
        "ENV",
        "PROMPT_COMMAND",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONSTARTUP",
        "PYTHONUSERBASE",
        "PYTHONINSPECT",
        "NODE_OPTIONS",
        "NODE_PATH",
        "PERL5OPT",
        "PERL5LIB",
        "RUBYOPT",
        "RUBYLIB",
        "JAVA_TOOL_OPTIONS",
        "GIT_SSH_COMMAND",
        "GIT_EXEC_PATH",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_SYSTEM",
    }
)
_FORBIDDEN_PREFIXES: Final = ("LD_", "DYLD_", "GIT_CONFIG_")
_CREDENTIAL_NAME: Final = re.compile(
    r"TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|API_?KEY|ACCESS_KEY|PRIVATE_KEY|SESSION|AUTH|COOKIE",
    re.IGNORECASE,
)


class CommandRefused(StepExecutionError):
    """The runner refused before running anything: nothing happened."""


class CommandInterrupted(StepExecutionError):
    """The person interrupted the process (SIGINT) while a command ran: its process group was
    ended and the changes in its copy were discarded, so the step settles as failed. The runner
    remembers it (``interrupted``) so the host can stop the drive at the next boundary."""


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
    ran without going through its copy (an unisolated command can do that)."""

    exit_code: int | None
    timed_out: bool
    output: str
    output_bytes: int
    changed: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()
    applied: bool = False
    not_applied: str = ""
    direct_changes: tuple[str, ...] = ()
    # The output passed the runner's hard cap, so the process group was killed.
    output_overflow: bool = False


class CommandRunner(Protocol):
    """Executes commands for the ``run_command`` handler. A runner that is an attested isolated
    runner says so with a class attribute ``isolated = True``; without it the pack treats it as
    unisolated (:data:`UNISOLATED_RUN_COMMAND`)."""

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
    cannot read this process's environment (a provider key) through ``/proc/$PPID/environ``. It
    also stops core dumps and debuggers attaching. Whether it took effect; elsewhere a no-op.
    Commands can still read whatever files this user can: it is not a security boundary."""
    if not sys.platform.startswith("linux"):
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    return int(libc.prctl(4, 0, 0, 0, 0)) == 0  # PR_SET_DUMPABLE = 4


def forbidden_variable(name: str) -> bool:
    """Whether a command's ``env`` may not set ``name``."""
    upper = name.upper()
    return (
        upper in _FORBIDDEN_NAMES
        or upper.startswith(_FORBIDDEN_PREFIXES)
        or _CREDENTIAL_NAME.search(upper) is not None
    )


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


# --------------------------------------------------------------------------- the local runner

type _Entry = tuple[str, str]


def _snapshot(root: Path, *, max_files: int, max_bytes: int) -> dict[str, _Entry]:
    """Every file under ``root`` (relative path → kind and content digest), links not followed."""
    entries: dict[str, _Entry] = {}
    total = 0
    for current, directories, names in os.walk(root, followlinks=False):
        here = Path(current)
        for name in [*names, *(d for d in directories if (here / d).is_symlink())]:
            path = here / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                entries[relative] = ("link", os.readlink(path))
            elif path.is_file():
                size = path.stat().st_size
                total += size
                if len(entries) >= max_files or total > max_bytes:
                    raise CommandRefused(
                        f"the workspace is too large to copy for a command (more than "
                        f"{max_files} files or {max_bytes} bytes)"
                    )
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                executable = "x" if os.access(path, os.X_OK) else "-"
                entries[relative] = ("file", f"{executable}{digest}")
            else:
                entries[relative] = ("other", "")
    return entries


class _KeptOutput:
    """A command's output as it streams: the first and last ``limit // 2`` bytes, and the size."""

    def __init__(self, limit: int) -> None:
        self.half = limit // 2
        self.head = bytearray()
        self.tail = bytearray()
        self.size = 0

    def add(self, chunk: bytes) -> None:
        self.size += len(chunk)
        room = self.half - len(self.head)
        if room > 0:
            self.head += chunk[:room]
            chunk = chunk[room:]
        self.tail += chunk
        del self.tail[: max(len(self.tail) - self.half, 0)]

    def text(self) -> str:
        head = bytes(self.head).decode("utf-8", errors="replace")
        omitted = self.size - len(self.head) - len(self.tail)
        if omitted <= 0:
            return head + bytes(self.tail).decode("utf-8", errors="replace")
        return (
            head
            + f"\n[... {omitted} bytes of output omitted ...]\n"
            + bytes(self.tail).decode("utf-8", errors="replace")
        )


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)


class UnisolatedLocalRunner:
    """Runs commands **on this machine, as this user, with no isolation** (see the module
    docstring). Construct it only with ``unisolated_host_commands=True``; anything else is
    refused, so no host gets it by default.

    ``path`` is the ``PATH`` commands see (default: this interpreter's directory and the system
    directories); ``max_wall_seconds`` caps every command's wall time."""

    # Not an isolated runner: the command pack never treats its commands as replay-safe, and a
    # mandate's "*" (any command in an attested isolated runner) never applies to it.
    isolated = False

    def __init__(
        self,
        *,
        unisolated_host_commands: bool,
        max_wall_seconds: int = 600,
        output_bytes: int = MAX_OUTPUT_BYTES,
        path: str | None = None,
        max_files: int = MAX_WORKSPACE_FILES,
        max_bytes: int = MAX_WORKSPACE_BYTES,
        max_output_bytes: int = MAX_STREAMED_OUTPUT_BYTES,
    ) -> None:
        self.max_output_bytes = max_output_bytes
        if unisolated_host_commands is not True:
            raise ValueError(
                "UnisolatedLocalRunner runs commands on this machine as this user with no "
                "isolation; construct it with unisolated_host_commands=True only when that is "
                "intended"
            )
        if max_wall_seconds < 1 or output_bytes < 1024:
            raise ValueError("max_wall_seconds must be positive and output_bytes at least 1024")
        self.max_wall_seconds = max_wall_seconds
        self.output_bytes = output_bytes
        self.path = path or os.pathsep.join(
            [os.path.dirname(sys.executable), "/usr/local/bin", "/usr/bin", "/bin"]
        )
        self.max_files = max_files
        self.max_bytes = max_bytes
        self.interrupted = False

    def environment(self, request: CommandRequest, scratch: Path) -> dict[str, str]:
        """The command's whole environment: built here, never inherited."""
        extra = dict(request.env or {})
        refused = sorted(name for name in extra if forbidden_variable(name))
        if refused:
            raise CommandRefused(
                "env may not set " + ", ".join(refused) + " (loader, interpreter, runner or "
                "credential variables)"
            )
        home, temporary = scratch / "home", scratch / "tmp"
        home.mkdir(exist_ok=True)
        temporary.mkdir(exist_ok=True)
        return {
            **extra,
            "PATH": self.path,
            "HOME": str(home),
            "TMPDIR": str(temporary),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "NO_COLOR": "1",
        }

    def run(
        self,
        workspace: Workspace,
        request: CommandRequest,
        *,
        writes_allowed: Callable[[Sequence[str]], str | None],
    ) -> CommandResult:
        before = _snapshot(workspace.root, max_files=self.max_files, max_bytes=self.max_bytes)
        scratch = Path(tempfile.mkdtemp(prefix="slimx-agent-command-")).resolve()
        try:
            copy = scratch / "workspace"
            try:
                shutil.copytree(workspace.root, copy, symlinks=True)
            except OSError as exc:  # a named pipe or an unreadable file, for example
                raise CommandRefused(f"the workspace could not be copied: {exc}") from None
            cwd = (copy / request.cwd).resolve() if request.cwd != "." else copy
            if not cwd.is_relative_to(copy) or not cwd.is_dir():
                raise CommandRefused(f"cwd {request.cwd!r} is not a directory in the workspace")
            env = self.environment(request, scratch)
            exit_code, timed_out, output, size, overflow = self._execute(request, cwd, env, scratch)
            limits = {"max_files": self.max_files * 2, "max_bytes": self.max_bytes * 2}
            after = _snapshot(copy, **limits)
            changed = tuple(sorted(p for p, entry in after.items() if before.get(p) != entry))
            deleted = tuple(sorted(p for p in before if p not in after))
            now = _snapshot(workspace.root, **limits)
            direct = tuple(sorted(p for p in {*before, *now} if before.get(p) != now.get(p)))
            applied, why = False, ""
            if request.apply and (changed or deleted):
                why = self._apply(
                    workspace, copy, after, changed, deleted, timed_out or overflow, writes_allowed
                )
                applied = not why
            return CommandResult(
                exit_code,
                timed_out,
                output,
                size,
                changed,
                deleted,
                applied,
                why,
                direct,
                output_overflow=overflow,
            )
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def _execute(
        self, request: CommandRequest, cwd: Path, env: dict[str, str], scratch: Path
    ) -> tuple[int | None, bool, str, int, bool]:
        """Run the command, reading its output as it streams: the head and tail are kept in
        memory (never a file), and past ``max_output_bytes`` the process group is killed."""
        deadline = time.monotonic() + min(request.wall_seconds, self.max_wall_seconds)
        try:
            process = subprocess.Popen(
                list(request.argv),
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
        except OSError as exc:
            raise CommandRefused(f"cannot start {request.argv[0]!r}: {exc.strerror}") from None
        assert process.stdout is not None
        kept = _KeptOutput(self.output_bytes)
        timed_out = overflow = False
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        timed_out = True
                        break
                    if not selector.select(timeout=min(remaining, 0.2)):
                        if process.poll() is not None:
                            break  # the command exited; whatever it left running is killed below
                        continue
                    chunk = os.read(process.stdout.fileno(), 65_536)
                    if not chunk:
                        break
                    kept.add(chunk)
                    if kept.size > self.max_output_bytes:
                        overflow = True
                        break
        except KeyboardInterrupt:
            # The command runs in its own session, so the terminal's SIGINT reached only this
            # process: end the command's process group before anything else.
            _kill_group(process)
            process.wait()
            process.stdout.close()
            self.interrupted = True
            raise CommandInterrupted(
                "interrupted (SIGINT): the command's process group was ended and the changes in "
                "its copy were discarded (anything it changed outside the copy is not known)"
            ) from None
        _kill_group(process)
        process.wait()
        process.stdout.close()
        exit_code = None if timed_out or overflow else process.returncode
        return exit_code, timed_out, kept.text(), kept.size, overflow

    def _apply(
        self,
        workspace: Workspace,
        copy: Path,
        after: Mapping[str, _Entry],
        changed: Sequence[str],
        deleted: Sequence[str],
        timed_out: bool,
        writes_allowed: Callable[[Sequence[str]], str | None],
    ) -> str:
        """Keep the command's changes when allowed; why not, otherwise ("" when kept)."""
        if timed_out:
            return (
                "the command was stopped (it timed out or its output passed the cap), so its "
                "changes were discarded"
            )
        special = [p for p in changed if after[p][0] != "file"]
        if special:
            return "the command created links or special files (" + ", ".join(special[:5]) + ")"
        for relative in [*changed, *deleted]:
            reason = writes_allowed([relative])
            if reason is not None:
                return f"{relative}: {reason_text(reason)} ({reason})"
        done = 0
        try:
            for relative in changed:
                # Written as a new file renamed into place (never rewritten in place), so a
                # hard-linked target's other names keep their content.
                source = copy / relative
                workspace.write(
                    relative,
                    source.read_bytes(),
                    limit=MAX_APPLIED_FILE_BYTES,
                    mode=source.stat().st_mode & 0o777,
                )
                done += 1
            for relative in deleted:
                workspace.delete(relative)
                done += 1
        except (OSError, StepExecutionError) as exc:
            total = len(changed) + len(deleted)
            return f"keeping the changes stopped after {done} of {total} files: {exc}"
        return ""


# --------------------------------------------------------------------------- the handler


def _listed(paths: Sequence[str]) -> str:
    shown = ", ".join(paths[:MAX_LISTED])
    return shown + (f" (+{len(paths) - MAX_LISTED} more)" if len(paths) > MAX_LISTED else "")


def describe(request: CommandRequest, result: CommandResult) -> str:
    """The observation text for one command."""
    where = "" if request.cwd == "." else f"   (in {request.cwd})"
    lines = [f"$ {request.shown}{where}"]
    if result.timed_out:
        lines.append(f"timed out after {request.wall_seconds} s; the process group was killed")
    elif result.output_overflow:
        lines.append(
            f"stopped: its output passed {result.output_bytes} bytes, the runner's cap; the "
            "process group was killed"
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
