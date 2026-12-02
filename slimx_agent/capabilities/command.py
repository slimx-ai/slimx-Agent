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
limit that kills the whole process group, and a cap on the output kept.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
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


def _kept_output(path: Path, limit: int) -> tuple[str, int]:
    size = path.stat().st_size
    with path.open("rb") as handle:
        if size <= limit:
            data = handle.read()
            return data.decode("utf-8", errors="replace"), size
        head = handle.read(limit // 2)
        handle.seek(size - limit // 2)
        tail = handle.read()
    omitted = size - len(head) - len(tail)
    text = (
        head.decode("utf-8", errors="replace")
        + f"\n[... {omitted} bytes of output omitted ...]\n"
        + tail.decode("utf-8", errors="replace")
    )
    return text, size


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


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
    ) -> None:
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
            exit_code, timed_out, output, size = self._execute(request, cwd, env, scratch)
            limits = {"max_files": self.max_files * 2, "max_bytes": self.max_bytes * 2}
            after = _snapshot(copy, **limits)
            changed = tuple(sorted(p for p, entry in after.items() if before.get(p) != entry))
            deleted = tuple(sorted(p for p in before if p not in after))
            now = _snapshot(workspace.root, **limits)
            direct = tuple(sorted(p for p in {*before, *now} if before.get(p) != now.get(p)))
            applied, why = False, ""
            if request.apply and (changed or deleted):
                why = self._apply(
                    workspace, copy, after, changed, deleted, timed_out, writes_allowed
                )
                applied = not why
            return CommandResult(
                exit_code, timed_out, output, size, changed, deleted, applied, why, direct
            )
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def _execute(
        self, request: CommandRequest, cwd: Path, env: dict[str, str], scratch: Path
    ) -> tuple[int | None, bool, str, int]:
        wall = min(request.wall_seconds, self.max_wall_seconds)
        out_path = scratch / "output"
        with out_path.open("wb") as out:
            try:
                process = subprocess.Popen(
                    list(request.argv),
                    cwd=cwd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )
            except OSError as exc:
                raise CommandRefused(f"cannot start {request.argv[0]!r}: {exc.strerror}") from None
            timed_out = False
            try:
                process.wait(timeout=wall)
            except subprocess.TimeoutExpired:
                timed_out = True
            _kill_group(process)
            process.wait()
        output, size = _kept_output(out_path, self.output_bytes)
        return (None if timed_out else process.returncode), timed_out, output, size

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
            return "the command timed out, so its changes were discarded"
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


def runs_isolated(runner: object) -> bool:
    """Whether a runner declares itself an isolated runner (``isolated = True``). Anything else
    is treated as unisolated: its commands are never replay-safe and never admitted by ``*``."""
    return getattr(runner, "isolated", False) is True
