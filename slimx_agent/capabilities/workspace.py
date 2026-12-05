"""The workspace pack: list, read, search, write and edit files inside one directory.

Every operation walks from the workspace root **one directory file descriptor at a time**,
opening each component without following links (``O_NOFOLLOW``), and acts on the last component
through its parent's descriptor. A component swapped for a link between a check and its use
cannot redirect the operation: there is no check-then-open on a path string. The rules:

- A path argument must be canonical (relative, no ``..``, ``.`` or empty segment, no backslash:
  :func:`~slimx_agent.actions.path_problem`), as the mandate already requires.
- Every component that exists must exist under **exactly** the spelling given. A spelling that
  differs from an existing entry only by case or Unicode normalization is refused: on a
  case-insensitive or normalizing filesystem it would name that entry (``.GIT`` is ``.git``)
  while the mandate judged a different string.
- No symbolic link is followed, for reads or writes; a link is reported with its target.
- Only regular files are read, written or edited: a named pipe, device, socket or directory is
  refused (opened non-blocking and checked again after opening).
- A write never changes a file in place: it writes a temporary file in the same directory and
  renames it over the target. A hard-linked target is therefore replaced, never rewritten, and
  the file's other names (possibly outside the workspace) keep their content. Reading a
  hard-linked file reads its shared content, like any file in the workspace.
- Sizes are bounded: files read, files written, listings and search results. Search matches
  literal text only (no regular expressions, which can take exponential time), optionally in
  files whose path matches a glob.

Reads are L0 (the run's own working copy) and replay-safe; writes are L2 draft writes that claim
the file they change, so the mandate's scope and protected paths decide them. POSIX only.

This pack's ``write_file`` is not the plan-mode built-in of that name: a catalog holds one of
them.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import stat
import unicodedata
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from slimx_agent.actions import (
    CLAIM_WRITES,
    READ,
    WRITE,
    ActionDescriptor,
    EffectLevel,
    Idempotency,
    path_claims,
    path_problem,
)
from slimx_agent.capabilities.base import Handler, ObservationSink, Pack, observe, safe_text
from slimx_agent.source_text import source_text_problem
from slimx_agent.tools import StepExecutionError


def utf8(name: str) -> bool:
    """Whether ``name`` is valid UTF-8 text (an undecodable file name holds lone surrogates)."""
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _escaped(name: str) -> str:
    """An undecodable name shown by its bytes: ``\\xff.txt``."""
    return os.fsencode(name).decode("utf-8", "backslashreplace")


MAX_READ_BYTES: Final = 1_000_000
MAX_WRITE_BYTES: Final = 1_000_000
MAX_READ_LINES: Final = 2_000
MAX_LIST_ENTRIES: Final = 2_000
MAX_SEARCH_HITS: Final = 200
MAX_SEARCH_FILE_BYTES: Final = 2_000_000
# Directories a listing or search does not descend into (they can still be read by path).
SKIPPED_DIRECTORIES: Final = frozenset({".git", ".hg", ".svn", "__pycache__", "node_modules"})

_PATH: Final = {"type": "string", "minLength": 1, "maxLength": 1024}
_CLOEXEC: Final = getattr(os, "O_CLOEXEC", 0)
_NOFOLLOW: Final = getattr(os, "O_NOFOLLOW", 0)
_DIRECTORY_FLAGS: Final = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | _NOFOLLOW | _CLOEXEC
_READ_FLAGS: Final = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | _NOFOLLOW | _CLOEXEC
_CREATE_FLAGS: Final = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW | _CLOEXEC


class WorkspaceError(StepExecutionError):
    """A path or content the workspace refuses; nothing was changed."""


def _fold(name: str) -> str:
    """``name`` without the differences a case-insensitive or normalizing filesystem ignores."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", name).casefold())


@dataclass(frozen=True)
class Written:
    """What one write did: whether it created the file, and whether the entry it replaced had
    other names (hard links), which keep their content."""

    created: bool
    hard_linked: bool


@dataclass(frozen=True)
class Entry:
    """One listing entry: its workspace path, kind (``file``, ``dir``, ``link``, ``other``) and
    size."""

    path: str
    kind: str
    size: int = 0


class Workspace:
    """One directory every workspace action is confined to."""

    def __init__(self, root: str | os.PathLike[str]) -> None:
        resolved = Path(root).resolve(strict=True)
        if not resolved.is_dir():
            raise ValueError(f"the workspace {resolved} is not a directory")
        self.root = resolved
        found = os.stat(resolved)
        self.identity = (found.st_dev, found.st_ino)

    # --- walking ----------------------------------------------------------------------------

    @contextmanager
    def _root(self) -> Iterator[int]:
        descriptor = os.open(self.root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | _CLOEXEC)
        try:
            found = os.fstat(descriptor)
            if (found.st_dev, found.st_ino) != self.identity:
                raise WorkspaceError("the workspace directory was replaced; nothing was done")
            yield descriptor
        finally:
            os.close(descriptor)

    @staticmethod
    def _parts(relative: str, *, directory: bool = False) -> list[str]:
        if directory and relative == ".":
            return []
        problem = path_problem(relative)
        if problem is None and not utf8(relative):
            problem = "the name is not valid UTF-8 (listed escaped); it cannot be read or written"
        if problem is not None:
            raise WorkspaceError(f"{safe_text(relative)!r}: {problem}")
        return relative.split("/")

    @staticmethod
    def _entry(parent: int, name: str, relative: str) -> os.stat_result | None:
        """The entry ``name`` in ``parent`` under exactly that spelling, or ``None`` when the
        directory has none. A name the directory lists differently but still resolves (a
        case-insensitive or normalizing filesystem: ``.GIT`` for ``.git``) is refused, because
        the path the mandate judged would not be the entry written. On a filesystem that keeps
        them apart, ``Makefile`` beside ``makefile`` is simply another name."""
        names = os.listdir(parent)
        if name in names:
            return os.stat(name, dir_fd=parent, follow_symlinks=False)
        try:
            os.stat(name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            return None
        folded = _fold(name)
        twin = next((other for other in names if _fold(other) == folded), "an existing entry")
        raise WorkspaceError(
            f"{relative!r}: {name!r} differs only by case or Unicode normalization from "
            f"{twin!r}, which this filesystem resolves it to; use the exact name"
        )

    @staticmethod
    def _link_refusal(parent: int, name: str, relative: str) -> WorkspaceError:
        target = os.readlink(name, dir_fd=parent)
        return WorkspaceError(
            f"{relative!r} passes through the symbolic link {name!r} (to {target!r}); links are "
            "not followed: use the real path"
        )

    @contextmanager
    def _directory(
        self, parts: Sequence[str], relative: str, *, create: bool = False
    ) -> Iterator[int]:
        """A descriptor for the directory ``parts``, walked from the root without following a
        link. ``create`` makes missing directories; otherwise a missing one raises
        ``FileNotFoundError``."""
        with self._root() as root:
            current = os.dup(root)
            try:
                for part in parts:
                    found = self._entry(current, part, relative)
                    if found is None:
                        if not create:
                            raise FileNotFoundError(f"{relative!r}: {part!r} does not exist")
                        os.mkdir(part, 0o755, dir_fd=current)
                    elif stat.S_ISLNK(found.st_mode):
                        raise self._link_refusal(current, part, relative)
                    elif not stat.S_ISDIR(found.st_mode):
                        raise WorkspaceError(f"{relative!r}: {part!r} is not a directory")
                    child = os.open(part, _DIRECTORY_FLAGS, dir_fd=current)
                    os.close(current)
                    current = child
                yield current
            finally:
                os.close(current)

    # --- files ------------------------------------------------------------------------------

    def _open_regular(self, parent: int, name: str, relative: str) -> int:
        found = self._entry(parent, name, relative)
        if found is None:
            raise WorkspaceError(f"{relative!r} is not a file in the workspace")
        if stat.S_ISLNK(found.st_mode):
            raise self._link_refusal(parent, name, relative)
        if stat.S_ISDIR(found.st_mode):
            raise WorkspaceError(f"{relative!r} is a directory, not a file")
        if not stat.S_ISREG(found.st_mode):
            raise WorkspaceError(f"{relative!r} is not a regular file; not opened")
        descriptor = os.open(name, _READ_FLAGS, dir_fd=parent)
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            os.close(descriptor)
            raise WorkspaceError(f"{relative!r} is not a regular file; not opened")
        return descriptor

    @staticmethod
    def _read_from(descriptor: int, limit: int) -> tuple[bytes, int]:
        size = os.fstat(descriptor).st_size
        chunks: list[bytes] = []
        remaining = limit
        while remaining > 0:
            chunk = os.read(descriptor, min(remaining, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks), size

    def read(self, relative: str, limit: int) -> tuple[bytes, int]:
        """Up to ``limit`` bytes of the regular file ``relative``, and its size."""
        parts = self._parts(relative)
        try:
            with self._directory(parts[:-1], relative) as parent:
                descriptor = self._open_regular(parent, parts[-1], relative)
                try:
                    return self._read_from(descriptor, limit)
                finally:
                    os.close(descriptor)
        except FileNotFoundError:
            raise WorkspaceError(f"{relative!r} is not a file in the workspace") from None

    def is_file(self, relative: str) -> bool:
        try:
            self.read(relative, 0)
        except WorkspaceError:
            return False
        return True

    def write(
        self, relative: str, data: bytes, *, limit: int | None = None, mode: int | None = None
    ) -> Written:
        """Replace (or create) the regular file ``relative`` with ``data`` (at most ``limit``
        bytes, default :data:`MAX_WRITE_BYTES`): a temporary file in the same directory renamed
        over the target, never an in-place rewrite."""
        limit = MAX_WRITE_BYTES if limit is None else limit
        if len(data) > limit:
            raise WorkspaceError(f"{relative!r}: {len(data)} bytes exceeds {limit}")
        parts = self._parts(relative)
        name = parts[-1]
        with self._directory(parts[:-1], relative, create=True) as parent:
            found = self._entry(parent, name, relative)
            if found is not None and stat.S_ISLNK(found.st_mode):
                raise self._link_refusal(parent, name, relative)
            if found is not None and not stat.S_ISREG(found.st_mode):
                raise WorkspaceError(f"{relative!r} is not a regular file; not written")
            if mode is None and found is not None:
                mode = stat.S_IMODE(found.st_mode)
            temporary = f".slimx-{uuid.uuid4().hex}.tmp"
            # A new file gets 0o666 less the umask, like any program's; a replaced file keeps
            # its permission bits, never setuid, setgid or sticky.
            descriptor = os.open(temporary, _CREATE_FLAGS, 0o666, dir_fd=parent)
            try:
                try:
                    view = memoryview(data)
                    while view:
                        view = view[os.write(descriptor, view) :]
                    if mode is not None:
                        os.fchmod(descriptor, mode & 0o777)
                finally:
                    os.close(descriptor)
                os.replace(temporary, name, src_dir_fd=parent, dst_dir_fd=parent)
            except BaseException:
                with suppress(FileNotFoundError):
                    os.unlink(temporary, dir_fd=parent)
                raise
            return Written(found is None, found is not None and found.st_nlink > 1)

    def delete(self, relative: str) -> None:
        """Remove the file or link ``relative`` (a missing one is already gone)."""
        parts = self._parts(relative)
        try:
            with self._directory(parts[:-1], relative) as parent:
                found = self._entry(parent, parts[-1], relative)
                if found is None:
                    return
                if stat.S_ISDIR(found.st_mode):
                    raise WorkspaceError(f"{relative!r} is a directory; not removed")
                os.unlink(parts[-1], dir_fd=parent)
        except FileNotFoundError:
            return

    # --- trees ------------------------------------------------------------------------------

    def entries(self, relative: str = ".", *, depth: int = 64) -> Iterator[Entry]:
        """Everything under the directory ``relative`` to ``depth`` levels, skipping the usual
        metadata directories, never following a link. Paths are workspace paths."""
        parts = self._parts(relative, directory=True)
        prefix = "" if not parts else relative + "/"
        try:
            with self._directory(parts, relative) as start:
                for current, directories, names, here in os.fwalk(
                    ".", dir_fd=start, follow_symlinks=False
                ):
                    level = 0 if current == "." else current.count("/")
                    directories[:] = sorted(d for d in directories if d not in SKIPPED_DIRECTORIES)
                    base = prefix + ("" if current == "." else current[2:] + "/")
                    for name in directories:
                        yield Entry(base + name, "dir")
                    for name in sorted(names):
                        found = os.stat(name, dir_fd=here, follow_symlinks=False)
                        if stat.S_ISLNK(found.st_mode):
                            yield Entry(base + name, "link")
                        elif stat.S_ISREG(found.st_mode):
                            yield Entry(base + name, "file", found.st_size)
                        else:
                            yield Entry(base + name, "other")
                    if level + 1 >= depth:
                        directories[:] = []
        except FileNotFoundError:
            raise WorkspaceError(f"{relative!r} is not a directory in the workspace") from None

    def read_tree(
        self, relative: str, max_size: int, include: Callable[[str], bool] = lambda path: True
    ) -> Iterator[tuple[str, bytes | None, int]]:
        """Every regular file under the directory ``relative`` whose path ``include`` accepts,
        in ONE walk: its workspace path, its content (``None`` past ``max_size``) and its size.
        Each file is opened through its own directory's handle without following a link, and
        checked again after opening."""
        parts = self._parts(relative, directory=True)
        prefix = "" if not parts else relative + "/"
        try:
            with self._directory(parts, relative) as start:
                for current, directories, names, here in os.fwalk(
                    ".", dir_fd=start, follow_symlinks=False
                ):
                    directories[:] = sorted(d for d in directories if d not in SKIPPED_DIRECTORIES)
                    base = prefix + ("" if current == "." else current[2:] + "/")
                    for name in sorted(names):
                        if not include(base + name):
                            continue
                        try:
                            descriptor = os.open(name, _READ_FLAGS, dir_fd=here)
                        except OSError:
                            continue  # a link (never followed), or gone
                        try:
                            found = os.fstat(descriptor)
                            if not stat.S_ISREG(found.st_mode):
                                continue
                            if found.st_size > max_size:
                                yield base + name, None, found.st_size
                                continue
                            data, size = self._read_from(descriptor, max_size)
                        finally:
                            os.close(descriptor)
                        yield base + name, data, size
        except FileNotFoundError:
            raise WorkspaceError(f"{relative!r} is not a directory in the workspace") from None


def _text(data: bytes) -> str | None:
    """``data`` as text, or ``None`` when it looks binary."""
    if b"\x00" in data[:8192]:
        return None
    return data.decode("utf-8", errors="replace")


def _numbered(lines: list[str], first: int) -> str:
    return "\n".join(f"{number:>6}| {line}" for number, line in enumerate(lines, start=first))


def _step_arguments(step: Any) -> Mapping[str, Any]:
    arguments = getattr(step, "arguments", None)
    if not isinstance(arguments, Mapping):
        raise WorkspaceError("the action carries no arguments")
    return arguments


# --------------------------------------------------------------------------- descriptors

LIST_FILES = ActionDescriptor(
    name="list_files",
    label="List files",
    family="workspace",
    capability=READ,
    level=EffectLevel.L0,
    idempotency=Idempotency.REPLAY_SAFE,
    arguments_schema={
        "type": "object",
        "properties": {
            "path": _PATH,
            "depth": {"type": "integer", "minimum": 1, "maximum": 8},
        },
        "additionalProperties": False,
    },
    description="List the files and directories in the workspace, or under one directory of it.",
    returns="one path per line (directories end with /), with file sizes; links are marked",
    limits=f"at most {MAX_LIST_ENTRIES} entries; depth 1 to 8 (default 3); "
    f"skips {', '.join(sorted(SKIPPED_DIRECTORIES))}",
)
READ_FILE = ActionDescriptor(
    name="read_file",
    label="Read file",
    family="workspace",
    capability=READ,
    level=EffectLevel.L0,
    idempotency=Idempotency.REPLAY_SAFE,
    arguments_schema={
        "type": "object",
        "properties": {
            "path": _PATH,
            "start_line": {"type": "integer", "minimum": 1},
            "max_lines": {"type": "integer", "minimum": 1, "maximum": MAX_READ_LINES},
        },
        "required": ["path"],
        "additionalProperties": False,
    },
    description="Read a text file from the workspace.",
    returns="the file's lines, each prefixed with its line number and '| ' (the prefix is not "
    "part of the file)",
    limits=f"at most {MAX_READ_LINES} lines and {MAX_READ_BYTES} bytes per read; use "
    "start_line for more; links are not followed; bytes that are not valid UTF-8 are shown as "
    "U+FFFD",
)
SEARCH_FILES = ActionDescriptor(
    name="search_files",
    label="Search files",
    family="workspace",
    capability=READ,
    level=EffectLevel.L0,
    idempotency=Idempotency.REPLAY_SAFE,
    arguments_schema={
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "minLength": 1, "maxLength": 200},
            "path": _PATH,
            "glob": {"type": "string", "minLength": 1, "maxLength": 200},
        },
        "required": ["pattern"],
        "additionalProperties": False,
    },
    description="Find the lines of workspace text files that contain a literal string, "
    "optionally only in files whose path matches a glob such as '*.py'.",
    returns="path:line: text for each matching line",
    limits=f"literal text only (no regular expressions); at most {MAX_SEARCH_HITS} matches; "
    f"files over {MAX_SEARCH_FILE_BYTES} bytes and binary files are skipped",
)
_LITERAL_TEXT: Final = {
    "type": "boolean",
    "description": "Explicitly intend diagnostic/reference-only text as literal file text.",
}


def _edit_source_problem(arguments: Mapping[str, Any]) -> str | None:
    return source_text_problem(arguments, fields=("old_text", "new_text"))


WRITE_FILE = ActionDescriptor(
    name="write_file",
    label="Write file",
    family="workspace",
    capability=WRITE,
    level=EffectLevel.L2,
    idempotency=Idempotency.IDEMPOTENCY_KEYED,
    arguments_schema={
        "type": "object",
        "properties": {
            "path": _PATH,
            "content": {"type": "string", "maxLength": MAX_WRITE_BYTES},
            "literal_text": _LITERAL_TEXT,
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    },
    claims=path_claims,
    claim_kinds=frozenset({CLAIM_WRITES}),
    extra_check=source_text_problem,
    description="Create a file in the workspace, or replace its whole content. Missing "
    "directories are created. Supply actual source text, never an omitted-text summary or "
    "observation reference; literal_text=true explicitly permits that text as literal content.",
    returns="whether the file was created or replaced, and its size",
    limits=f"content up to {MAX_WRITE_BYTES} bytes; the mandate decides which paths may change",
)
EDIT_FILE = ActionDescriptor(
    name="edit_file",
    label="Edit file",
    family="workspace",
    capability=WRITE,
    level=EffectLevel.L2,
    idempotency=Idempotency.IDEMPOTENCY_KEYED,
    arguments_schema={
        "type": "object",
        "properties": {
            "path": _PATH,
            "old_text": {"type": "string", "minLength": 1, "maxLength": MAX_WRITE_BYTES},
            "new_text": {"type": "string", "maxLength": MAX_WRITE_BYTES},
            "replace_all": {"type": "boolean"},
            "literal_text": _LITERAL_TEXT,
        },
        "required": ["path", "old_text", "new_text"],
        "additionalProperties": False,
    },
    claims=path_claims,
    claim_kinds=frozenset({CLAIM_WRITES}),
    extra_check=_edit_source_problem,
    description="Replace exact text in a workspace file. old_text must occur exactly once "
    "unless replace_all is true; copy it from the file without the line-number prefix. "
    "Use actual text, never an omitted-text summary or observation reference. literal_text=true "
    "permits intentional literal text, including matching a historical marker to repair it.",
    returns="how many occurrences were replaced, with the changed lines in context",
    limits="the file must be text; bytes that are not valid UTF-8 are kept as they are (text "
    "holding them cannot be matched); the mandate decides which paths may change",
)

DESCRIPTORS: Final = (LIST_FILES, READ_FILE, SEARCH_FILES, WRITE_FILE, EDIT_FILE)


# --------------------------------------------------------------------------- handlers


def _list(workspace: Workspace, arguments: Mapping[str, Any]) -> tuple[str, int]:
    relative = str(arguments.get("path", "."))
    depth = int(arguments.get("depth", 3))
    lines: list[str] = []
    for entry in workspace.entries(relative, depth=depth):
        if not utf8(entry.path):
            lines.append(
                f"{_escaped(entry.path)} (name is not valid UTF-8; shown escaped; it cannot be "
                "read or written)"
            )
        elif entry.kind == "dir":
            lines.append(entry.path + "/")
        elif entry.kind == "file":
            lines.append(f"{entry.path} ({entry.size} bytes)")
        else:
            lines.append(f"{entry.path} -> ({entry.kind})")
        if len(lines) > MAX_LIST_ENTRIES:
            break
    shown = sorted(lines)[:MAX_LIST_ENTRIES]
    if len(lines) > MAX_LIST_ENTRIES:
        shown.append(f"(listing stopped at {MAX_LIST_ENTRIES} entries)")
    return "\n".join(shown) or "(empty)", len(shown)


def _read(workspace: Workspace, arguments: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    relative = str(arguments["path"])
    data, size = workspace.read(relative, MAX_READ_BYTES)
    # The content digest of the whole file, when the whole file was read: a strategy compares
    # it with the host's view of the workspace to know whether what it read is still current.
    whole = {"sha256": "sha256:" + hashlib.sha256(data).hexdigest()} if size == len(data) else {}
    text = _text(data)
    if text is None:
        return f"{relative} is a binary file ({size} bytes); not shown.", {"bytes": size}
    lines = text.splitlines()
    start = int(arguments.get("start_line", 1))
    count = int(arguments.get("max_lines", MAX_READ_LINES))
    chosen = lines[start - 1 : start - 1 + count]
    header = f"{relative} ({size} bytes, {len(lines)} lines"
    if size > MAX_READ_BYTES:
        header += f"; only the first {MAX_READ_BYTES} bytes were read"
    header += ")"
    refs = {"bytes": size, "lines": len(lines), **whole}
    if not chosen:
        return f"{header}\n(no lines from line {start})", refs
    end = start + len(chosen) - 1
    footer = f"\n(lines {start}-{end} of {len(lines)})" if end < len(lines) or start > 1 else ""
    return f"{header}\n{_numbered(chosen, start)}{footer}", refs


def _search(workspace: Workspace, arguments: Mapping[str, Any]) -> tuple[str, int]:
    pattern = str(arguments["pattern"])
    relative = str(arguments.get("path", "."))
    wanted = arguments.get("glob")

    def chosen(path: str) -> bool:
        return utf8(path) and not (
            isinstance(wanted, str) and not fnmatch.fnmatchcase(path, wanted)
        )

    files: Iterator[tuple[str, bytes | None, int]]
    if relative != "." and workspace.is_file(relative):
        content, length = workspace.read(relative, MAX_SEARCH_FILE_BYTES + 1)
        files = iter([(relative, content, length)] if chosen(relative) else [])
    else:
        # One walk with directory handles; never a walk from the root per file.
        files = workspace.read_tree(relative, MAX_SEARCH_FILE_BYTES, chosen)
    hits: list[str] = []
    for path, data, size in files:
        text = _text(data) if data is not None and size <= MAX_SEARCH_FILE_BYTES else None
        if text is None:
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if pattern in line:
                hits.append(f"{path}:{number}: {line[:300]}")
                if len(hits) > MAX_SEARCH_HITS:
                    break
        if len(hits) > MAX_SEARCH_HITS:
            break
    shown = hits[:MAX_SEARCH_HITS]
    if len(hits) > MAX_SEARCH_HITS:
        shown.append(f"(stopped at {MAX_SEARCH_HITS} matches)")
    return "\n".join(shown) or "(no matches)", min(len(hits), MAX_SEARCH_HITS)


def _linked_note(written: Written) -> str:
    return (
        "; it had other names (hard links), which keep their old content"
        if written.hard_linked
        else ""
    )


_NOT_UNICODE: Final = "holds text that is not valid Unicode (a lone surrogate); not written"


def _write(workspace: Workspace, arguments: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    if problem := WRITE_FILE.check_arguments(arguments):
        raise WorkspaceError(problem)
    relative = str(arguments["path"])
    content = str(arguments["content"])
    if not utf8(content):
        raise WorkspaceError(f"the content for {relative} {_NOT_UNICODE}")
    data = content.encode("utf-8")
    written = workspace.write(relative, data)
    verb = "created" if written.created else "replaced"
    return f"{verb} {relative} ({len(data)} bytes){_linked_note(written)}", {
        "path": relative,
        "bytes": len(data),
        "created": written.created,
    }


def _edit(workspace: Workspace, arguments: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    if problem := EDIT_FILE.check_arguments(arguments):
        raise WorkspaceError(problem)
    relative = str(arguments["path"])
    data, size = workspace.read(relative, MAX_WRITE_BYTES + 1)
    if size > MAX_WRITE_BYTES:
        raise WorkspaceError(f"{relative!r} is larger than {MAX_WRITE_BYTES} bytes; not edited")
    if _text(data) is None:
        raise WorkspaceError(f"{relative!r} is a binary file; not edited")
    # Bytes that are not valid UTF-8 are kept exactly as they are (``surrogateescape`` round
    # trip): an edit changes nothing outside its replacement.
    text = data.decode("utf-8", "surrogateescape")
    old, new = str(arguments["old_text"]), str(arguments["new_text"])
    if not (utf8(old) and utf8(new)):
        raise WorkspaceError(f"old_text or new_text {_NOT_UNICODE}")
    count = text.count(old)
    if count == 0:
        hint = (
            " (the file holds bytes that are not valid UTF-8, which read_file shows as U+FFFD; "
            "text that holds them cannot be matched)"
            if not utf8(text)
            else ""
        )
        raise WorkspaceError(f"old_text does not occur in {relative}; read the file again{hint}")
    if count > 1 and not arguments.get("replace_all"):
        raise WorkspaceError(
            f"old_text occurs {count} times in {relative}; give more context or replace_all"
        )
    first = text.index(old)
    changed = text.replace(old, new) if arguments.get("replace_all") else text.replace(old, new, 1)
    raw = changed.encode("utf-8", "surrogateescape")
    written = workspace.write(relative, raw)
    line = changed.count("\n", 0, first) + 1
    lines = raw.decode("utf-8", errors="replace").splitlines()  # shown as read_file shows it
    low = max(line - 3, 1)
    high = min(line + new.count("\n") + 3, len(lines))
    context = _numbered(lines[low - 1 : high], low)
    replaced = count if arguments.get("replace_all") else 1
    summary = f"replaced {replaced} occurrence(s) in {relative}{_linked_note(written)}"
    return f"{summary}\n{context}", {"path": relative, "replacements": replaced}


def _handler(workspace: Workspace, sink: ObservationSink, action: str) -> Handler:
    def handle(context: Any, run: Any, step: Any, profile: Any, /) -> dict[str, Any] | None:
        arguments = _step_arguments(step)
        try:
            if action == "list_files":
                text, entries = _list(workspace, arguments)
                return observe(sink, text, entries=entries)
            if action == "read_file":
                text, refs = _read(workspace, arguments)
                return observe(sink, text, **refs)
            if action == "search_files":
                text, matches = _search(workspace, arguments)
                return observe(sink, text, matches=matches)
            if action == "write_file":
                text, refs = _write(workspace, arguments)
            else:
                text, refs = _edit(workspace, arguments)
            return observe(sink, text, **refs)
        except OSError as exc:
            raise WorkspaceError(f"{action}: {exc.strerror or exc}") from None

    return handle


def pack(workspace: Workspace, observations: ObservationSink) -> Pack:
    """The workspace pack over one :class:`Workspace`, storing what it observed in
    ``observations``."""
    return Pack(
        DESCRIPTORS,
        {d.name: _handler(workspace, observations, d.name) for d in DESCRIPTORS},
    )
