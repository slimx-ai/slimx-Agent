"""Capability packs: workspace confinement, the command pack, notes, redaction."""

from __future__ import annotations

import os
import stat
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from slimx_agent import contracts
from slimx_agent.capabilities import command, notes, workspace
from slimx_agent.capabilities.base import Pack, catalog_of, observe, redact
from slimx_agent.capabilities.command import (
    CommandRefused,
    CommandRequest,
    command_request,
    describe,
)
from slimx_agent.capabilities.notes import MemoryNotebook, Note
from slimx_agent.capabilities.workspace import Workspace, WorkspaceError
from slimx_agent.mandate import Mandate, ResourceScope
from slimx_agent.native import MemoryObservations
from slimx_agent.tools import ToolRegistry


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("def app():\n    return 1\n", encoding="utf-8")
    (root / "README.md").write_text("# demo\nhello world\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    return root


def _call(pack: Pack, name: str, **arguments: Any) -> dict[str, Any]:
    step = SimpleNamespace(id="s1", type=name, arguments=arguments)
    result = pack.handlers[name](None, None, step, None)
    assert result is not None
    return result


def _text(observations: MemoryObservations, refs: dict[str, Any]) -> str:
    ref = refs["observation"]
    return observations.read(ref, 0, observations.size(ref))


def _workspace_pack(root: Path) -> tuple[Pack, MemoryObservations]:
    observations = MemoryObservations()
    return workspace.pack(Workspace(root), observations), observations


# --------------------------------------------------------------------------- confinement


@pytest.mark.parametrize("path", ["/etc/passwd", "../outside", "src/../../x", "src\\app.py", " a"])
def test_every_workspace_action_refuses_a_path_that_is_not_canonical(ws, path):
    pack, _ = _workspace_pack(ws)
    for name, arguments in (
        ("read_file", {"path": path}),
        ("write_file", {"path": path, "content": "x"}),
        ("edit_file", {"path": path, "old_text": "a", "new_text": "b"}),
        ("list_files", {"path": path}),
        ("search_files", {"pattern": "x", "path": path}),
    ):
        with pytest.raises(WorkspaceError):
            _call(pack, name, **arguments)
    assert not (ws.parent / "outside").exists()


def test_a_symlink_cannot_lead_a_read_or_a_write_outside_the_workspace(ws, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    (ws / "escape").symlink_to(outside, target_is_directory=True)
    (ws / "secret-link.txt").symlink_to(outside / "secret.txt")
    pack, _ = _workspace_pack(ws)
    with pytest.raises(WorkspaceError, match="symbolic link 'escape'"):
        _call(pack, "read_file", path="escape/secret.txt")
    with pytest.raises(WorkspaceError, match="symbolic link"):
        _call(pack, "read_file", path="secret-link.txt")
    with pytest.raises(WorkspaceError, match="symbolic link"):
        _call(pack, "write_file", path="escape/new.txt", content="x")
    with pytest.raises(WorkspaceError, match="symbolic link"):
        _call(pack, "write_file", path="escape/deeper/new.txt", content="x")
    with pytest.raises(WorkspaceError, match="symbolic link"):
        _call(pack, "edit_file", path="secret-link.txt", old_text="secret", new_text="x")
    assert sorted(p.name for p in outside.iterdir()) == ["secret.txt"]
    assert (outside / "secret.txt").read_text(encoding="utf-8") == "secret"


def test_a_write_through_a_link_that_stays_inside_is_refused_too(ws):
    # The mandate judged the path as written: a link inside the workspace could redirect the write
    # to a protected directory (here .git).
    (ws / "docs").symlink_to(ws / ".git", target_is_directory=True)
    pack, _ = _workspace_pack(ws)
    with pytest.raises(WorkspaceError, match="symbolic link"):
        _call(pack, "write_file", path="docs/hooks/pre-commit", content="evil")
    assert not (ws / ".git" / "hooks").exists()
    # Links are not followed for reads either; the refusal names the real path.
    with pytest.raises(WorkspaceError, match=r"to '.*\.git'\); links are not followed"):
        _call(pack, "read_file", path="docs/config")


def test_a_link_at_the_final_component_is_never_followed(ws):
    (ws / "planted").symlink_to(ws / "README.md")
    with pytest.raises(WorkspaceError, match="symbolic link"):
        Workspace(ws).write("planted", b"x")
    assert (ws / "README.md").read_text(encoding="utf-8").startswith("# demo")
    Workspace(ws).delete("planted")
    Workspace(ws).delete("never-existed/x")
    assert not (ws / "planted").exists() and (ws / "README.md").exists()
    with pytest.raises(WorkspaceError, match="is a directory"):
        Workspace(ws).delete("src")
    with pytest.raises(WorkspaceError, match="not a directory"):
        Workspace(ws).write("README.md/x", b"x")


def test_a_file_is_checked_again_after_it_is_opened(ws, monkeypatch):
    os.mkfifo(ws / "pipe")
    real_entry = Workspace._entry

    def regular(parent: int, name: str, relative: str) -> Any:
        found = real_entry(parent, name, relative)
        # The listing said "regular file"; it was swapped for a pipe before the open.
        return os.stat(ws / "README.md") if name == "pipe" else found

    monkeypatch.setattr(Workspace, "_entry", staticmethod(regular))
    with pytest.raises(WorkspaceError, match="not a regular file; not opened"):
        Workspace(ws).read("pipe", 10)


def test_missing_paths_and_pipes_are_reported_plainly(ws, monkeypatch):
    target = Workspace(ws)
    with pytest.raises(WorkspaceError, match="not a file in the workspace"):
        target.read("missing/x.txt", 10)
    target.delete("src/none.txt")
    os.mkfifo(ws / "src" / "pipe")
    pack, observations = _workspace_pack(ws)
    assert "src/pipe -> (other)" in _text(observations, _call(pack, "list_files"))
    real_read = Workspace.read

    def vanishing(self: Workspace, relative: str, limit: int) -> Any:
        if relative == "README.md":
            raise WorkspaceError("gone")
        return real_read(self, relative, limit)

    monkeypatch.setattr(Workspace, "read", vanishing)
    assert _call(pack, "search_files", pattern="def")["matches"] == 1


def test_a_replaced_workspace_root_is_refused(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    target = Workspace(root)
    root.rename(tmp_path / "moved")
    root.mkdir()
    with pytest.raises(WorkspaceError, match="was replaced"):
        target.read("x", 1)


def test_a_failed_write_leaves_no_temporary_file(ws, monkeypatch):
    def broken(*args: Any, **kwargs: Any) -> None:
        raise OSError("rename failed")

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError, match="rename failed"):
        Workspace(ws).write("new.txt", b"x")
    monkeypatch.undo()
    assert not [p for p in os.listdir(ws) if p.endswith(".tmp")] and not (ws / "new.txt").exists()


def test_a_workspace_root_must_be_an_existing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        Workspace(tmp_path / "missing")
    (tmp_path / "file").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        Workspace(tmp_path / "file")


@pytest.fixture
def case_folding(monkeypatch):
    """Make directory lookups behave like a case-insensitive, normalizing filesystem: a name
    resolves to the entry it folds to (what macOS and Windows volumes do)."""
    import unicodedata

    real = os.stat

    def fold(name: str) -> str:
        return unicodedata.normalize("NFC", name).casefold()

    def folding_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
        parent = kwargs.get("dir_fd")
        if parent is not None and isinstance(path, str) and path not in os.listdir(parent):
            twin = next((n for n in os.listdir(parent) if fold(n) == fold(path)), None)
            if twin is not None:
                return real(twin, *args, **kwargs)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", folding_stat)


def test_names_that_differ_only_by_case_are_legitimate_where_the_filesystem_keeps_them_apart(ws):
    (ws / "makefile").write_text("old\n")
    pack, _ = _workspace_pack(ws)
    assert _call(pack, "write_file", path="Makefile", content="new\n")["created"] is True
    assert (ws / "makefile").read_text() == "old\n" and (ws / "Makefile").read_text() == "new\n"


@pytest.mark.parametrize("path", [".GIT/hooks/pre-commit", ".Git/config", "SRC/app.py"])
def test_a_spelling_that_differs_only_by_case_from_an_existing_entry_is_refused(
    ws, path, case_folding
):
    # On a case-insensitive filesystem ".GIT" IS ".git", so the mandate's view (which matched
    # the spelling it was given) and the file written would differ.
    pack, _ = _workspace_pack(ws)
    with pytest.raises(WorkspaceError, match="differs only by case or Unicode normalization"):
        _call(pack, "write_file", path=path, content="evil")
    with pytest.raises(WorkspaceError, match="differs only by case or Unicode normalization"):
        _call(pack, "read_file", path=path)
    assert sorted(p.name for p in ws.iterdir()) == [".git", "README.md", "src"]


def test_a_spelling_that_differs_only_by_unicode_normalization_is_refused(ws, case_folding):
    composed = "café.txt"
    (ws / composed).write_text("menu", encoding="utf-8")
    decomposed = "café.txt"
    pack, _ = _workspace_pack(ws)
    with pytest.raises(WorkspaceError, match="differs only by case or Unicode normalization"):
        _call(pack, "write_file", path=decomposed, content="x")
    assert sorted(os.listdir(ws)).count(decomposed) == 0
    assert _call(pack, "read_file", path=composed)["bytes"] == 4


def test_a_write_to_a_hard_linked_file_never_changes_the_file_outside(ws, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    os.link(outside, ws / "linked.txt")
    os.link(outside, ws / "edited.txt")
    pack, observations = _workspace_pack(ws)
    refs = _call(pack, "write_file", path="linked.txt", content="inside")
    assert "hard link" in _text(observations, refs)
    _call(pack, "edit_file", path="edited.txt", old_text="outside", new_text="changed")
    assert outside.read_text(encoding="utf-8") == "outside"
    assert (ws / "linked.txt").read_text() == "inside" and os.stat(ws / "linked.txt").st_nlink == 1
    assert (ws / "edited.txt").read_text() == "changed"
    # Reading a hard-linked file reads the shared content, like any file in the workspace.
    os.link(outside, ws / "shared.txt")
    assert _call(pack, "read_file", path="shared.txt")["bytes"] == len("outside")


def test_writes_and_reads_refuse_anything_but_a_regular_file(ws):
    os.mkfifo(ws / "pipe")
    pack, _ = _workspace_pack(ws)
    outcome: dict[str, Any] = {}

    def attempt() -> None:
        for name, arguments in (
            ("write_file", {"path": "pipe", "content": "x"}),
            ("read_file", {"path": "pipe"}),
            ("edit_file", {"path": "pipe", "old_text": "a", "new_text": "b"}),
        ):
            try:
                _call(pack, name, **arguments)
            except WorkspaceError as exc:
                outcome[name] = str(exc)

    worker = threading.Thread(target=attempt, daemon=True)
    worker.start()
    worker.join(timeout=10)
    assert not worker.is_alive(), "a workspace action blocked on a named pipe"
    assert set(outcome) == {"write_file", "read_file", "edit_file"}
    assert all("not a regular file" in message for message in outcome.values())
    assert stat.S_ISFIFO(os.lstat(ws / "pipe").st_mode)


def test_a_directory_swapped_for_a_link_mid_write_cannot_redirect_it(ws, tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    (ws / "sub").mkdir()
    real_open = os.open
    swapped: list[bool] = []

    def swap_then_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        # Just before the file itself is opened, the directory becomes a link to outside.
        name = str(path)
        if not swapped and name.endswith(("x.txt", ".tmp")):
            swapped.append(True)
            os.rename(ws / "sub", ws / "sub-real")
            os.symlink(outside, ws / "sub", target_is_directory=True)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap_then_open)
    pack, _ = _workspace_pack(ws)
    try:
        _call(pack, "write_file", path="sub/x.txt", content="data")
    except WorkspaceError:
        pass
    monkeypatch.undo()
    assert swapped and list(outside.iterdir()) == []


# --------------------------------------------------------------------------- reads


def test_list_files_shows_entries_to_a_depth_and_skips_metadata(ws):
    (ws / "src" / "deep" / "deeper").mkdir(parents=True)
    (ws / "src" / "deep" / "deeper" / "x.py").write_text("", encoding="utf-8")
    (ws / "link").symlink_to(ws / "README.md")
    pack, observations = _workspace_pack(ws)
    text = _text(observations, _call(pack, "list_files"))
    assert "src/" in text and "src/app.py (" in text and "link -> (link)" in text
    assert ".git" not in text and "deeper/x.py" not in text
    shallow = _text(observations, _call(pack, "list_files", depth=1))
    assert "src/app.py" not in shallow and "src/" in shallow
    nested = _text(observations, _call(pack, "list_files", path="src", depth=8))
    assert "src/deep/deeper/x.py" in nested
    with pytest.raises(WorkspaceError, match="not a directory"):
        _call(pack, "list_files", path="README.md")


def test_list_files_stops_at_its_entry_cap(ws, monkeypatch):
    monkeypatch.setattr(workspace, "MAX_LIST_ENTRIES", 3)
    for index in range(6):
        (ws / f"f{index}.txt").write_text("", encoding="utf-8")
    pack, observations = _workspace_pack(ws)
    refs = _call(pack, "list_files")
    assert refs["entries"] == 4
    assert "(listing stopped at 3 entries)" in _text(observations, refs)
    empty = ws / "empty"
    empty.mkdir()
    assert _text(observations, _call(pack, "list_files", path="empty")) == "(empty)"


def test_read_file_numbers_lines_and_pages(ws):
    (ws / "long.txt").write_text("\n".join(f"line {n}" for n in range(1, 11)), encoding="utf-8")
    pack, observations = _workspace_pack(ws)
    text = _text(observations, _call(pack, "read_file", path="long.txt", max_lines=3))
    assert "     1| line 1" in text and "line 4" not in text and "(lines 1-3 of 10)" in text
    later = _text(observations, _call(pack, "read_file", path="long.txt", start_line=9))
    assert "    10| line 10" in later and "(lines 9-10 of 10)" in later
    past = _text(observations, _call(pack, "read_file", path="long.txt", start_line=20))
    assert "(no lines from line 20)" in past
    whole = _text(observations, _call(pack, "read_file", path="README.md"))
    assert "(lines" not in whole and "2 lines" in whole


def test_read_file_bounds_size_and_refuses_binary_and_directories(ws, monkeypatch):
    monkeypatch.setattr(workspace, "MAX_READ_BYTES", 10)
    (ws / "blob.bin").write_bytes(b"\x00\x01\x02")
    pack, observations = _workspace_pack(ws)
    assert "binary file" in _text(observations, _call(pack, "read_file", path="blob.bin"))
    text = _text(observations, _call(pack, "read_file", path="README.md"))
    assert "byte_limit" in text and "continuation" in text
    with pytest.raises(WorkspaceError, match="not a file"):
        _call(pack, "read_file", path="src")
    with pytest.raises(WorkspaceError, match="not a file"):
        _call(pack, "read_file", path="missing.txt")


def test_search_is_literal_only_so_a_pathological_pattern_cannot_hang_the_drive(ws):
    (ws / "long.txt").write_text("a" * 40 + "!\n", encoding="utf-8")
    problem = workspace.SEARCH_FILES.check_arguments({"pattern": "(a+)+$", "regex": True})
    assert problem is not None and "regex" in problem
    pack, observations = _workspace_pack(ws)
    started = time.monotonic()
    refs = _call(pack, "search_files", pattern="(a+)+$")
    assert refs["matches"] == 0 and time.monotonic() - started < 5
    (ws / "src" / "b.txt").write_text("hello there\n", encoding="utf-8")
    only_py = _text(observations, _call(pack, "search_files", pattern="hello", glob="*.md"))
    assert "README.md:2" in only_py and "b.txt" not in only_py


def test_search_files_finds_literal_matches_within_bounds(ws, monkeypatch):
    (ws / "blob.bin").write_bytes(b"hello\x00world")
    (ws / "alias.md").symlink_to(ws / "README.md")
    pack, observations = _workspace_pack(ws)
    text = _text(observations, _call(pack, "search_files", pattern="hello"))
    assert "README.md:2: hello world" in text and "blob.bin" not in text
    assert "alias.md" not in text  # a linked file is searched once, under its own name
    one = _text(observations, _call(pack, "search_files", pattern="return", path="src/app.py"))
    assert "src/app.py:2" in one
    nested = _text(observations, _call(pack, "search_files", pattern="def", path="src"))
    assert "src/app.py:1: def app():" in nested
    assert _call(pack, "search_files", pattern="absent")["matches"] == 0
    with pytest.raises(WorkspaceError, match="not a directory"):
        _call(pack, "search_files", pattern="x", path="missing")
    monkeypatch.setattr(workspace, "MAX_SEARCH_HITS", 2)
    (ws / "many.txt").write_text("x\n" * 10, encoding="utf-8")
    capped = _call(pack, "search_files", pattern="x", path="many.txt")
    assert capped["matches"] == 2 and "(stopped at 2 matches)" in _text(observations, capped)
    assert capped["coverage"] == "partial" and capped["reason"] == "hit_limit"
    limited = _call(pack, "search_files", pattern="hello", max_file_bytes=4, path="README.md")
    assert limited["matches"] == 0 and limited["coverage"] == "partial"
    assert limited["files_skipped"] == 1 and limited["reason"] == "file_limit"
    assert "inconclusive" in _text(observations, limited)


@pytest.mark.parametrize("lines", [9000, 10500, 21000])
def test_requested_line_and_search_reach_the_end_of_larger_files(ws, lines):
    path = ws / "large"
    path.write_bytes((b"A" * 99 + b"\n") * lines + b"NEEDLE\n")
    pack, observations = _workspace_pack(ws)
    read = _call(pack, "read_file", path="large", start_line=lines + 1)
    assert f"{lines + 1}| NEEDLE" in _text(observations, read)
    assert read["lines"] == lines + 1 and read["bytes_scanned"] == path.stat().st_size
    search = _call(pack, "search_files", path="large", pattern="NEEDLE")
    assert f"large:{lines + 1}: NEEDLE" in _text(observations, search)
    assert search["complete"] is True and search["files_scanned"] == 1
    assert search["bytes_scanned"] == path.stat().st_size


def test_read_continuation_inside_utf8_line_requires_the_same_file_and_access(ws):
    path = ws / "page"
    path.write_text("abc🦉xyz\r\nnext", encoding="utf-8")
    pack, observations = _workspace_pack(ws)
    first = _call(pack, "read_file", path="page", max_bytes=5)
    assert "sha256" not in first and first["coverage"] == "partial"
    assert first["reason"] == "byte_limit" and first["end_column"] == 3
    assert "1| abc" in _text(observations, first) and "�" not in _text(observations, first)
    resume = {"path": "page", "continuation": first["continuation"]}
    assert workspace.READ_FILE.check_arguments(resume) is None
    second = _call(pack, "read_file", **resume, max_lines=1)
    assert "1| 🦉xyz" in _text(observations, second) and second["start_column"] == 4
    assert second["reason"] == "line_limit"
    last = _call(pack, "read_file", path="page", continuation=second["continuation"])
    assert "2| next" in _text(observations, last)
    assert last["complete"] and "continuation" not in last and "sha256" not in last
    with pytest.raises(WorkspaceError, match="continuation"):
        _call(pack, "read_file", **resume, start_line=2)
    with pytest.raises(WorkspaceError, match="continuation"):
        _call(pack, "read_file", path="page", continuation="malformed")
    with pytest.raises(WorkspaceError, match="UTF-8"):
        _call(pack, "read_file", **resume, max_bytes=2)
    replacement = ws / "replacement"
    replacement.write_bytes(b"X" * path.stat().st_size)
    replacement.replace(path)
    with pytest.raises(WorkspaceError, match="continuation"):
        _call(pack, "read_file", **resume)
    path.unlink()
    with pytest.raises(WorkspaceError, match="not a file"):
        _call(pack, "read_file", **resume)


def test_literal_search_centers_a_hit_across_stream_boundaries_and_reports_column(ws):
    from io import DEFAULT_BUFFER_SIZE

    prefix = "A" * (DEFAULT_BUFFER_SIZE - 1)
    (ws / "giant").write_text(prefix + "🔎NEEDLE" + prefix + "\r\n" + "B" * 320 + "NEEDLE")
    pack, observations = _workspace_pack(ws)
    results = _call(pack, "search_files", path="giant", pattern="NEEDLE")
    text = _text(observations, results)
    assert text.count("NEEDLE") == 2 and f"column {DEFAULT_BUFFER_SIZE + 1}" in text
    assert "column 321" in text and len(text) < 800
    split = _call(pack, "search_files", path="giant", pattern="AA🔎N")
    assert "AA🔎N" in _text(observations, split)
    page = _call(pack, "read_file", path="giant")
    assert prefix + "🔎NEEDLE" + prefix in _text(observations, page)
    assert page["lines"] == 2


def test_search_reports_partial_scans_even_with_hits_and_no_denied_name(ws, monkeypatch):
    (ws / "private.txt").write_text("private text")
    pack, observations = _workspace_pack(ws)
    real_open = os.open

    def deny(path, *args, **kwargs):
        if path == "private.txt":
            raise PermissionError
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", deny)
    result = _call(pack, "search_files", pattern="hello")
    assert result["coverage"] == "partial" and result["matches"] == 1
    assert result["files_scanned"] == 2 and result["files_skipped"] == 1
    assert "private" not in _text(observations, result)
    assert "unavailable" in _text(observations, result)
    empty = _call(pack, "search_files", pattern="absent")
    assert empty["matches"] == 0 and empty["coverage"] == "partial"
    assert "inconclusive" in _text(observations, empty)
    absent = _call(pack, "search_files", pattern="absent", glob="*.md")
    assert absent["matches"] == 0 and absent["coverage"] == "complete"
    assert _text(observations, absent) == "(no matches)"


# --------------------------------------------------------------------------- writes


def test_write_file_creates_parents_and_replaces(ws):
    pack, observations = _workspace_pack(ws)
    refs = _call(pack, "write_file", path="new/dir/file.txt", content="one")
    assert refs["created"] is True and (ws / "new/dir/file.txt").read_text() == "one"
    refs = _call(pack, "write_file", path="new/dir/file.txt", content="two!")
    assert refs["created"] is False and refs["bytes"] == 4
    assert _text(observations, refs) == "replaced new/dir/file.txt (4 bytes)"


def test_write_size_is_bounded(ws, monkeypatch):
    monkeypatch.setattr(workspace, "MAX_WRITE_BYTES", 3)
    target = Workspace(ws)
    with pytest.raises(WorkspaceError, match="exceeds"):
        target.write("big.txt", b"four")
    assert not (ws / "big.txt").exists()


def test_edit_file_replaces_exact_text_once_or_everywhere(ws):
    (ws / "x.py").write_text("a = 1\nb = 1\nc = 2\n", encoding="utf-8")
    pack, observations = _workspace_pack(ws)
    with pytest.raises(WorkspaceError, match="occurs 2 times"):
        _call(pack, "edit_file", path="x.py", old_text="= 1", new_text="= 3")
    refs = _call(pack, "edit_file", path="x.py", old_text="c = 2", new_text="c = 4")
    assert refs["replacements"] == 1 and "     3| c = 4" in _text(observations, refs)
    refs = _call(pack, "edit_file", path="x.py", old_text="= 1", new_text="= 5", replace_all=True)
    assert refs["replacements"] == 2
    assert (ws / "x.py").read_text() == "a = 5\nb = 5\nc = 4\n"
    with pytest.raises(WorkspaceError, match="does not occur"):
        _call(pack, "edit_file", path="x.py", old_text="zzz", new_text="y")
    with pytest.raises(WorkspaceError, match="not a file"):
        _call(pack, "edit_file", path="nope.py", old_text="a", new_text="b")


def test_edit_file_refuses_binary_and_oversized_files(ws, monkeypatch):
    (ws / "blob.bin").write_bytes(b"ab\x00cd")
    pack, _ = _workspace_pack(ws)
    with pytest.raises(WorkspaceError, match="binary"):
        _call(pack, "edit_file", path="blob.bin", old_text="ab", new_text="x")
    monkeypatch.setattr(workspace, "MAX_WRITE_BYTES", 4)
    with pytest.raises(WorkspaceError, match="larger than"):
        _call(pack, "edit_file", path="README.md", old_text="demo", new_text="x")


def test_handlers_turn_os_errors_and_missing_arguments_into_declared_failures(ws):
    pack, _ = _workspace_pack(ws)
    (ws / "ro").mkdir()
    (ws / "ro").chmod(0o500)
    try:
        if os.access(ws / "ro", os.W_OK):  # running as root: permissions do not stop writes
            pytest.skip("permissions are not enforced for this user")
        with pytest.raises(WorkspaceError, match="write_file"):
            _call(pack, "write_file", path="ro/x.txt", content="x")
    finally:
        (ws / "ro").chmod(0o700)
    with pytest.raises(WorkspaceError, match="no arguments"):
        pack.handlers["read_file"](None, None, SimpleNamespace(id="s", arguments=None), None)


def test_workspace_descriptors_are_complete_and_claim_what_they_write():
    catalog = catalog_of(
        contracts.GRANTABLE_TOOLS, workspace.pack(Workspace("."), MemoryObservations())
    )
    assert catalog.names == ("list_files", "read_file", "search_files", "write_file", "edit_file")
    for descriptor in catalog.descriptors:
        assert descriptor.description and descriptor.returns and descriptor.limits
    write = catalog.get("edit_file")
    assert write is not None
    profile = write.profile({"path": "src/a.py", "old_text": "a", "new_text": "b"})
    assert profile.claims.writes == ("src/a.py",) and profile.established


# --------------------------------------------------------------------------- notes


def test_record_note_is_kept_once_per_step():
    notebook = MemoryNotebook()
    pack = notes.pack(notebook)
    step = SimpleNamespace(id="s7", arguments={"kind": "finding", "text": "the bug is in greet"})
    assert pack.handlers["record_note"](None, None, step, None) == {"note": "s7"}
    pack.handlers["record_note"](None, None, step, None)
    assert notebook.notes() == (Note("s7", "finding", "the bug is in greet"),)
    with pytest.raises(Exception, match="no arguments"):
        pack.handlers["record_note"](None, None, SimpleNamespace(id="s8"), None)
    registry: ToolRegistry[Any, Any, Any, Any] = ToolRegistry()
    pack.register(registry)
    assert registry.step_types == ("record_note",) and pack.names == ("record_note",)


# --------------------------------------------------------------------------- redaction


@pytest.mark.parametrize(
    ("text", "hidden"),
    [
        ("key sk-abcdefghijklmnopqrstuvwx end", "sk-abcdefghijklmnopqrstuvwx"),
        ("aws AKIAABCDEFGHIJKLMNOP", "AKIAABCDEFGHIJKLMNOP"),
        ("gh ghp_" + "a" * 36, "ghp_" + "a" * 36),
        ("pat github_pat_" + "b" * 40, "github_pat_" + "b" * 40),
        ("slack xoxb-1234567890-abc", "xoxb-1234567890-abc"),
        ("google AIza" + "c" * 35, "AIza" + "c" * 35),
        ("Authorization: Bearer abcdefghijklmnop.qrs", "abcdefghijklmnop.qrs"),
        ("export API_TOKEN='s3cr3t-value'", "s3cr3t-value"),
        ("DB_PASSWORD=hunter2hunter2", "hunter2hunter2"),
        (
            "-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----",
            "MIIabc",
        ),
        ("-----BEGIN OPENSSH PRIVATE KEY-----\ncut short", "cut short"),
    ],
)
def test_redaction_masks_credentials_of_known_shapes(text, hidden):
    masked = redact(text)
    assert hidden not in masked and "redacted" in masked


def test_redaction_leaves_ordinary_text_and_observe_stores_the_masked_text():
    assert redact("tokens = 3; password reset docs") == "tokens = 3; password reset docs"
    observations = MemoryObservations()
    refs = observe(observations, "SECRET_KEY=abcdefgh", size=1)
    assert refs["size"] == 1
    assert "abcdefgh" not in _text(observations, refs)


# --------------------------------------------------------------------------- the command pack


def _request(*argv: str, **fields: Any) -> CommandRequest:
    return CommandRequest(argv=argv, shown=" ".join(argv), **fields)


def test_command_requests_follow_the_contract_arguments():
    request = command_request({"argv": ["pytest", "-q"], "cwd": "src", "apply": True})
    assert request.argv == ("pytest", "-q") and request.shown == "pytest -q"
    assert request.cwd == "src" and request.apply and request.network == "none"
    line = command_request({"command": "make test", "env": {"A": "1"}, "wall_seconds": 9})
    assert line.argv == ("/bin/sh", "-c", "make test") and line.env == {"A": "1"}
    assert line.wall_seconds == 9 and not line.apply


def test_the_observation_text_says_what_happened_to_the_changes():
    request = _request("make", apply=True)
    base = command.CommandResult(1, False, "boom\n", 5, changed=("a.py",) * 60)
    assert "(+10 more)" in describe(request, base) and "exit code: 1" in describe(request, base)
    assert "not kept: nope" in describe(
        request, command.CommandResult(0, False, "", 0, changed=("a",), not_applied="nope")
    )
    assert "kept in the workspace" in describe(
        request, command.CommandResult(0, False, "", 0, deleted=("a",), applied=True)
    )
    assert "discarded (run with apply" in describe(
        _request("make"), command.CommandResult(0, False, "", 0, changed=("a",))
    )
    timed = describe(
        _request("make", wall_seconds=3, cwd="src"), command.CommandResult(None, True, "", 0)
    )
    assert "timed out after 3 s" in timed and "(in src)" in timed and "(no output)" in timed


def test_the_command_pack_runs_through_the_runner_under_the_effective_mandate(ws):
    observations = MemoryObservations()
    mandates: list[Any] = []

    class Runner:
        def run(self, workspace_, request, *, writes_allowed):
            mandates.append(writes_allowed(["ok.txt"]))
            return command.CommandResult(0, False, "done", 4, changed=("src/ok.txt",), applied=True)

    mandate = Mandate(
        brief_digest="sha256:b",
        actor="member",
        auto_level=None,
        grants=frozenset(),
        scope=ResourceScope(file_globs=("src/**",)),
    )
    pack = command.pack(Workspace(ws), Runner(), lambda run: mandate, observations)
    assert pack.names == ("run_command",)
    step = SimpleNamespace(id="s1", arguments={"argv": ["make"], "apply": True})
    refs = pack.handlers["run_command"](None, None, step, None)
    assert refs is not None and refs["exit_code"] == 0 and refs["applied"] is True
    assert mandates == ["out_of_scope"]
    assert "$ make" in _text(observations, refs)
    with pytest.raises(CommandRefused, match="no arguments"):
        pack.handlers["run_command"](None, None, SimpleNamespace(id="s2"), None)


def test_the_command_pack_reuses_the_contract_descriptor():
    assert command.RUN_COMMAND is contracts.BUILTIN_ACTIONS.get("run_command")
    assert command.RUN_COMMAND.description and command.RUN_COMMAND.returns


def test_single_long_line_can_be_resumed_until_done_without_losing_text(ws):
    path = ws / "giant"
    line = "x" * (workspace.MAX_READ_BYTES + 5)
    path.write_text(line + "TAIL")
    pack, obs = _workspace_pack(ws)
    first = _call(pack, "read_file", path="giant")
    second = _call(pack, "read_file", path="giant", continuation=first["continuation"])
    assert first["end_column"] + 1 == second["start_column"]
    assert (
        _text(obs, first).splitlines()[1][8:] + _text(obs, second).splitlines()[1][8:]
        == line + "TAIL"
    )


def test_read_stops_on_a_line_boundary_and_streams_crlf(ws):
    from io import DEFAULT_BUFFER_SIZE

    (ws / "lines").write_text("a" * (DEFAULT_BUFFER_SIZE - 1) + "\r\nnext\n")
    pack, obs = _workspace_pack(ws)
    first = _call(pack, "read_file", path="lines", max_bytes=DEFAULT_BUFFER_SIZE - 1)
    assert first["end_line"] == 1 and first["end_column"] == DEFAULT_BUFFER_SIZE - 1
    rest = _call(pack, "read_file", path="lines", continuation=first["continuation"])
    assert "2| next" in _text(obs, rest) and rest["lines"] == 2
    (ws / "too_many").write_bytes(b"0123456789\n" * 100_000)
    selected = _call(pack, "read_file", path="too_many", max_lines=1)
    assert "lines" not in selected and selected["bytes_scanned"] < selected["bytes"]


def test_search_skips_files_that_fail_mid_read_and_discards_their_hits(ws, monkeypatch):
    (ws / "fault").write_bytes(b"MATCH\n" + b"r" * 200_000)
    pack, obs = _workspace_pack(ws)
    original = Workspace._read_from

    def broken(descriptor, limit):
        if os.lseek(descriptor, 0, os.SEEK_CUR) > 0:
            raise OSError("private name")
        return original(descriptor, limit)

    monkeypatch.setattr(Workspace, "_read_from", staticmethod(broken))
    result = _call(pack, "search_files", pattern="MATCH", path="fault")
    assert result["matches"] == 0 and result["files_skipped"] == 1
    assert "private" not in _text(obs, result) and result["coverage"] == "partial"


def test_read_refuses_a_file_that_changed_during_the_read(ws, monkeypatch):
    pack, _ = _workspace_pack(ws)
    original = Workspace._read_from

    def raced(descriptor, limit):
        data = original(descriptor, limit)
        if limit:
            (ws / "README.md").write_text("replaced")
        return data

    monkeypatch.setattr(Workspace, "_read_from", staticmethod(raced))
    with pytest.raises(WorkspaceError, match="changed while reading"):
        _call(pack, "read_file", path="README.md")
    monkeypatch.setattr(Workspace, "_read_from", staticmethod(lambda *_: (b"", 8)))
    with pytest.raises(WorkspaceError, match="ended before"):
        _call(pack, "read_file", path="README.md")


def test_read_tree_keeps_whole_file_contract_and_search_applies_glob_to_single_file(ws):
    source = Workspace(ws)
    found = {name: data for name, data, _ in source.read_tree(".", 20)}
    assert found == {"README.md": (ws / "README.md").read_bytes(), "src/app.py": None}
    pack, _ = _workspace_pack(ws)
    result = _call(pack, "search_files", path="README.md", pattern="hello", glob="*.py")
    assert result["matches"] == 0 and result["files_scanned"] == 0
