"""An example HOST command runner for SlimX-Agent. It is not part of the package.

**This runs commands on this machine, as this user, with no isolation.** A command can read,
change or delete anything this user can, and reach the network whatever its ``network``
argument says. It exists for disposable environments only, such as a throwaway container that
holds nothing you need and no credential you care about. A real host supplies a runner that
attests isolation (``isolated = True``) and keeps commands away from everything else, the run's
state directory included.

SlimX-Agent decides, governs and records commands; it never runs one. This module is what a
host's side of that looks like at its simplest: it implements the
:class:`~slimx_agent.capabilities.command.CommandRunner` port and attests nothing, so the
mandate labels its commands "(no isolation)", never replays them and never lets ``*`` admit
them. Use it from the command line, from a path outside the workspace (the command line refuses
a runner the agent could have written), with::

    slimx-agent run ... --runner /opt/runners/local_runner.py:make_runner --allow-command PREFIX

What it does, as conveniences rather than guarantees: each command runs in a temporary copy of
the workspace, with an explicit minimal environment (never this process's; credential, loader
and interpreter variables refused), a wall-clock limit that kills its process group, and output
read as it streams (head and tail kept in memory, never a file) with the process group killed
past a hard cap. Only with ``apply: true`` are the changes in the copy written back (a file's
content and its executable bit; a change of other metadata in the copy is not kept), and only
the ones the mandate's file rule allows (``writes_allowed``). It reports every change it can
see completely: the files the command changed in its copy, whether they were kept, and every
entry in the workspace that differs after the command from before it in content, type,
permission bits, modification time or link target, directories included by type and permission
bits only (``direct_changes``: the command's, or another process's); when its bounded snapshot
cannot cover the copy or the workspace, cannot read an entry, or keeping the changes stopped
part way, it says it cannot list them (``changes_listed=False``). Ctrl-C while a command runs
makes the package call ``interrupt()``, which ends the command's process group; the step
settles as failed (``interrupted`` tells the host to stop).

What it does not close: a command that starts its own session (``setsid``, a daemon) outlives
the kill; a command can read any file this user can, the run's state directory and, unless the
host process made itself non-dumpable, that process's environment.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final

from slimx_agent.capabilities.command import CommandRefused, CommandRequest, CommandResult
from slimx_agent.capabilities.workspace import Workspace
from slimx_agent.mandate import reason_text
from slimx_agent.tools import StepExecutionError

# Output kept per command (head and tail when longer).
MAX_OUTPUT_BYTES: Final = 64_000
# Output a command may produce before its process group is killed (it is streamed, never stored).
MAX_STREAMED_OUTPUT_BYTES: Final = 16_000_000
# Largest file a command's change may write back into the workspace.
MAX_APPLIED_FILE_BYTES: Final = 50_000_000
MAX_WORKSPACE_FILES: Final = 20_000
MAX_WORKSPACE_BYTES: Final = 512_000_000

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


class CommandInterrupted(StepExecutionError):
    """The person interrupted the process (SIGINT) while a command ran: its process group was
    ended and the changes in its copy were discarded, so the step settles as failed."""


def forbidden_variable(name: str) -> bool:
    """Whether a command's ``env`` may not set ``name``."""
    upper = name.upper()
    return (
        upper in _FORBIDDEN_NAMES
        or upper.startswith(_FORBIDDEN_PREFIXES)
        or _CREDENTIAL_NAME.search(upper) is not None
    )


# One entry of a snapshot: its kind, what a command's copy keeps of it under ``apply`` (a file's
# content and executable bit, a link's target), and its metadata (permission bits and, for
# anything but a directory, modification time), which a change made directly in the workspace is
# judged by as well.
type _Entry = tuple[str, str, str]
UNREADABLE: Final = "unreadable"


def _snapshot(root: Path, *, max_files: int, max_bytes: int) -> dict[str, _Entry]:
    """Every entry including ``root`` as ``.`` (relative path → kind, kept content, metadata), links not
    followed: files, links, directories (empty ones included) and anything else. An entry that
    cannot be read is kept as ``unreadable`` (a comparison involving it is not complete). Every
    entry counts against ``max_files``, not only regular files: past it, or past ``max_bytes``
    of file content, the walk stops and the workspace is refused."""
    entries: dict[str, _Entry] = {}
    total = 0
    too_large = CommandRefused(
        f"the workspace is too large to copy for a command (more than {max_files} entries or "
        f"{max_bytes} bytes)"
    )
    if max_files < 1:
        raise too_large
    try:
        found = root.lstat()
        if not stat.S_ISDIR(found.st_mode):
            # A replaced root is not a workspace directory we can compare or walk safely.
            return {".": (UNREADABLE, "", "")}
        entries["."] = ("dir", "", f"{stat.S_IMODE(found.st_mode):o}")
    except OSError:
        entries["."] = (UNREADABLE, "", "")

    def unreadable(error: OSError) -> None:
        if error.filename:
            entries[Path(error.filename).relative_to(root).as_posix()] = (UNREADABLE, "", "")

    for current, directories, names in os.walk(root, onerror=unreadable, followlinks=False):
        here = Path(current)
        # Counted before anything in this directory is read or kept: a workspace of empty
        # directories, links or special files must not grow the snapshot, or the walk, past
        # the bound that regular files are held to.
        if len(entries) + len(names) + len(directories) > max_files:
            raise too_large
        for name in [*names, *directories]:
            path = here / name
            relative = path.relative_to(root).as_posix()
            try:
                found = path.lstat()
                meta = f"{stat.S_IMODE(found.st_mode):o}:{found.st_mtime_ns}"
                if stat.S_ISLNK(found.st_mode):
                    entries[relative] = ("link", os.readlink(path), meta)
                elif stat.S_ISDIR(found.st_mode):
                    # Type and permission bits, never the modification time: what a directory
                    # holds is compared entry by entry, and a file created and removed in it
                    # meanwhile (a lock file another process takes) leaves only that time behind.
                    entries[relative] = ("dir", "", f"{stat.S_IMODE(found.st_mode):o}")
                elif stat.S_ISREG(found.st_mode):
                    total += found.st_size
                    if total > max_bytes:
                        raise too_large
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    executable = "x" if found.st_mode & stat.S_IXUSR else "-"
                    entries[relative] = ("file", f"{executable}{digest}", meta)
                else:
                    entries[relative] = ("other", "", meta)
            except OSError:
                entries[relative] = (UNREADABLE, "", "")
    return entries


def _kept(entry: _Entry | None) -> tuple[str, str] | None:
    """What a command's copy keeps of an entry under ``apply``: its kind and content (never a
    directory, whose own changes are not kept)."""
    if entry is None or entry[0] == "dir":
        return None
    return entry[0], entry[1]


def _bounded_snapshot(root: Path, *, max_files: int, max_bytes: int) -> dict[str, _Entry] | None:
    """:func:`_snapshot`, or ``None`` when it cannot cover ``root``: more than it can hold, or
    an entry it cannot read."""
    try:
        entries = _snapshot(root, max_files=max_files, max_bytes=max_bytes)
    except CommandRefused:
        return None
    return None if any(entry[0] == UNREADABLE for entry in entries.values()) else entries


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
    refused, so nothing gets it by accident.

    ``path`` is the ``PATH`` commands see (default: this interpreter's directory and the system
    directories); ``max_wall_seconds`` caps every command's wall time."""

    # It attests no isolation: its commands are never replay-safe, and a mandate's "*" (any
    # command in an attested isolated runner) never applies to it.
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
        # Set when the person interrupted a running command: the host stops the drive.
        self.interrupted = False
        self._process: subprocess.Popen[bytes] | None = None

    def interrupt(self) -> None:
        """The person interrupted the process (SIGINT) while a command ran: end the command's
        process group now (the command runs in its own session, so the terminal's signal reached
        only the host process). The command's step then settles as failed."""
        self.interrupted = True
        process = self._process
        if process is not None:
            _kill_group(process)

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
            exit_code, timed_out, output, size, overflow = self._execute(request, cwd, env)
            # What changed, compared with the snapshot taken before the command: in its copy
            # (its own changes: content and the executable bit, what it can keep) and in the
            # workspace itself (changes made directly: content, type, permission bits,
            # modification times and link targets; a directory by its type and permission bits).
            # A snapshot that cannot cover the copy or the workspace (past its bounds, or an
            # entry it cannot read) lists nothing, and the report says so
            # (``changes_listed=False``) instead of listing part of it.
            limits = {"max_files": self.max_files * 2, "max_bytes": self.max_bytes * 2}
            after = _bounded_snapshot(copy, **limits)
            now = _bounded_snapshot(workspace.root, **limits)
            listed = after is not None and now is not None
            changed: tuple[str, ...] = ()
            deleted: tuple[str, ...] = ()
            direct: tuple[str, ...] = ()
            if after is not None:
                changed = tuple(
                    sorted(
                        p
                        for p, entry in after.items()
                        if _kept(entry) is not None and _kept(before.get(p)) != _kept(entry)
                    )
                )
                deleted = tuple(
                    sorted(p for p, entry in before.items() if _kept(entry) and p not in after)
                )
            if now is not None:
                direct = tuple(sorted(p for p in {*before, *now} if before.get(p) != now.get(p)))
            applied, why = False, ""
            if request.apply and after is None:
                why = "the command's changes could not all be listed, so none was kept"
            elif request.apply and (changed or deleted):
                why, kept_changed, kept_deleted, incomplete = self._apply(
                    workspace,
                    copy,
                    after or {},
                    changed,
                    deleted,
                    timed_out or overflow,
                    writes_allowed,
                )
                applied = not why or bool(kept_changed or kept_deleted)
                if why and applied:
                    # The listed changes were kept; the reason names the rest. Applying is
                    # not transactional, and the failed operation may itself be incomplete.
                    changed, deleted = kept_changed, kept_deleted
                listed = listed and not incomplete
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
                changes_listed=listed,
            )
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def _execute(
        self, request: CommandRequest, cwd: Path, env: dict[str, str]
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
        self._process = process
        kept = _KeptOutput(self.output_bytes)
        timed_out = overflow = False
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while not self.interrupted:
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
        finally:
            self._process = None
            _kill_group(process)
            process.wait()
            process.stdout.close()
        if self.interrupted:
            raise CommandInterrupted(
                "interrupted (SIGINT): the command's process group was ended and the changes in "
                "its copy were discarded (anything it changed outside the copy is not known)"
            )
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
    ) -> tuple[str, tuple[str, ...], tuple[str, ...], bool]:
        """Why keeping stopped (empty on success), and the writes and removals that returned
        successfully, plus whether an apply failed and left an incomplete report. A failure
        does not roll back earlier changes."""
        if timed_out:
            return (
                (
                    "the command was stopped (it timed out or its output passed the cap), so its "
                    "changes were discarded"
                ),
                (),
                (),
                False,
            )
        special = [p for p in changed if after[p][0] != "file"]
        if special:
            special_list = ", ".join(special[:5])
            return f"the command created links or special files ({special_list})", (), (), False
        for relative in [*changed, *deleted]:
            reason = writes_allowed([relative])
            if reason is not None:
                return f"{relative}: {reason_text(reason)} ({reason})", (), (), False
        kept_changed: list[str] = []
        kept_deleted: list[str] = []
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
                kept_changed.append(relative)
            for relative in deleted:
                workspace.delete(relative)
                kept_deleted.append(relative)
        except (OSError, StepExecutionError) as exc:
            total = len(changed) + len(deleted)
            done = len(kept_changed) + len(kept_deleted)
            remaining = [*changed[len(kept_changed) :], *deleted[len(kept_deleted) :]]
            return (
                (
                    f"keeping the changes stopped after {done} of {total} files at {relative}: "
                    f"{exc}; not kept: {', '.join(remaining)}"
                ),
                tuple(kept_changed),
                tuple(kept_deleted),
                True,
            )
        return "", tuple(kept_changed), tuple(kept_deleted), False


def make_runner(workspace_root: Path) -> UnisolatedLocalRunner:
    """The entry point for ``slimx-agent run --runner examples/local_runner.py:make_runner``:
    a runner for the workspace at ``workspace_root`` (this runner needs nothing from it)."""
    return UnisolatedLocalRunner(unisolated_host_commands=True)
