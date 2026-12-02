"""What the reference host keeps in a run's state directory, besides the journal.

A state directory holds, for one run:

- ``journal.jsonl``: the run store (:class:`~slimx_agent.reference.store.JsonlRunStore`);
- ``run.json``: the run's configuration: objective, mandate, finish check and strategy settings;
- ``checkpoint.json``: the native strategy's state (output format, working notes, a one-line
  log per action with its arguments, guidance texts);
- ``observations/``: the redacted, size-capped text each action observed (file excerpts,
  listings, command output), so a resumed run can read it again by reference;
- ``notes.jsonl``: notes recorded with ``record_note``;
- ``guidance.jsonl``: guidance posted to the run (``slimx-agent guide``) and which was applied;
- ``prompts.jsonl``: only when asked for (``record_prompts``): every model request and reply.

Without ``record_prompts`` nothing in the directory holds a model prompt. Deleting the
directory deletes the run.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from slimx_agent.capabilities.notes import Note
from slimx_agent.model import ModelCapabilities, ModelPort, ModelReply, ModelRequest
from slimx_agent.objective import Guidance

_REF = re.compile(r"^obs-[0-9]{1,9}$")


def write_atomically(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` in one step (a reader sees the old or the new file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def append_line(path: Path, entry: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_lines(path: Path) -> list[dict[str, Any]]:
    """The JSON objects in a JSON-lines file; a line cut short by a crash is skipped."""
    if not path.exists():
        return []
    found: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            found.append(value)
    return found


class FileObservations:
    """Observation text in a directory, one file per reference (``obs-N``)."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        numbers = [
            int(path.stem.split("-", 1)[1])
            for path in self.directory.glob("obs-*.txt")
            if _REF.match(path.stem)
        ]
        self._next = max(numbers, default=0) + 1

    def _path(self, ref: str) -> Path:
        if not _REF.match(ref):
            raise KeyError(ref)
        path = self.directory / f"{ref}.txt"
        if not path.is_file():
            raise KeyError(ref)
        return path

    def put(self, text: str, /) -> str:
        ref = f"obs-{self._next}"
        self._next += 1
        write_atomically(self.directory / f"{ref}.txt", text)
        return ref

    def size(self, ref: str, /) -> int:
        return len(self._path(ref).read_text(encoding="utf-8"))

    def read(self, ref: str, offset: int, length: int, /) -> str:
        return self._path(ref).read_text(encoding="utf-8")[offset : offset + length]


class FileCheckpoints:
    """The strategy's checkpoint, one JSON file per run in a directory."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.directory = Path(directory)

    def _path(self, run_id: str) -> Path:
        name = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:16]
        return self.directory / f"checkpoint-{name}.json"

    def load(self, run_id: str, /) -> Mapping[str, Any] | None:
        path = self._path(run_id)
        if not path.exists():
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None

    def save(self, run_id: str, state: Mapping[str, Any], /) -> None:
        write_atomically(self._path(run_id), json.dumps(state, sort_keys=True, default=str))


class JsonlNotebook:
    """A :class:`~slimx_agent.capabilities.notes.Notebook` in a JSON-lines file."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self._notes = {
            str(entry["key"]): Note(str(entry["key"]), str(entry["kind"]), str(entry["text"]))
            for entry in read_lines(self.path)
            if {"key", "kind", "text"} <= set(entry)
        }

    def add(self, note: Note, /) -> None:
        if note.key in self._notes:
            return
        self._notes[note.key] = note
        append_line(self.path, {"key": note.key, "kind": note.kind, "text": note.text})

    def notes(self) -> Sequence[Note]:
        return tuple(self._notes.values())


class GuidanceInbox:
    """Guidance for a running objective: posted by a person (or another process), taken by the
    host at the next action boundary. Kept in memory, or in a JSON-lines file another process
    can append to."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._memory: list[dict[str, Any]] = []

    def _entries(self) -> list[dict[str, Any]]:
        return read_lines(self.path) if self.path is not None else list(self._memory)

    def _add(self, entry: dict[str, Any]) -> None:
        if self.path is not None:
            append_line(self.path, entry)
        else:
            self._memory.append(entry)

    def post(self, text: str) -> str:
        if not text.strip():
            raise ValueError("guidance needs text")
        guidance_id = f"g-{uuid.uuid4().hex[:10]}"
        self._add({"id": guidance_id, "text": text.strip()})
        return guidance_id

    def pending(self) -> list[Guidance]:
        entries = self._entries()
        applied = {str(i) for entry in entries for i in entry.get("applied", [])}
        return [
            Guidance(str(entry["id"]), str(entry["text"]))
            for entry in entries
            if "id" in entry and "text" in entry and str(entry["id"]) not in applied
        ]

    def applied(self, ids: Sequence[str]) -> None:
        self._add({"applied": list(ids)})


class RecordingModel:
    """A model port that also appends every request and reply to a JSON-lines file. Used only
    when a person asks for prompts to be recorded."""

    def __init__(self, model: ModelPort, path: str | os.PathLike[str]) -> None:
        self._model = model
        self.path = Path(path)

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._model.capabilities

    def complete(self, request: ModelRequest) -> ModelReply:
        reply = self._model.complete(request)
        append_line(
            self.path,
            {
                "purpose": request.purpose,
                "messages": [{"role": m.role, "text": m.text} for m in request.messages],
                "actions": [spec.name for spec in request.actions],
                "json": request.reply_schema is not None,
                "reply": {
                    "text": reply.text,
                    "calls": [
                        {"name": c.name, "arguments": c.arguments} for c in reply.action_calls
                    ],
                    "stop": reply.stop,
                    "input_tokens": reply.usage.input_tokens,
                    "output_tokens": reply.usage.output_tokens,
                },
            },
        )
        return reply
