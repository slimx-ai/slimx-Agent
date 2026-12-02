"""The notes pack: ``record_note``, observations and findings kept inside the run.

A note is part of the run's own record (L0): the host shows it to people following the work and
keeps it with the run's outcome. It is keyed by the step that recorded it, so recording the same
step again changes nothing; a note identical to one already kept (same kind and text) is not
kept twice and answers with the existing note's reference.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol

from slimx_agent.actions import MODEL, ActionDescriptor, EffectLevel, Idempotency
from slimx_agent.capabilities.base import Handler, Pack
from slimx_agent.tools import StepExecutionError

NOTE_KINDS: Final = ("observation", "finding", "decision", "question")
MAX_NOTE_CHARS: Final = 4_000


@dataclass(frozen=True)
class Note:
    key: str
    kind: str
    text: str


class Notebook(Protocol):
    """Where a run's notes are kept. ``add`` is idempotent per ``key``."""

    def add(self, note: Note, /) -> None: ...

    def notes(self) -> Sequence[Note]: ...


class MemoryNotebook:
    """A :class:`Notebook` in memory."""

    def __init__(self) -> None:
        self._notes: dict[str, Note] = {}

    def add(self, note: Note, /) -> None:
        self._notes.setdefault(note.key, note)

    def notes(self) -> Sequence[Note]:
        return tuple(self._notes.values())


RECORD_NOTE = ActionDescriptor(
    name="record_note",
    label="Record note",
    family="notes",
    capability=MODEL,
    level=EffectLevel.L0,
    idempotency=Idempotency.IDEMPOTENCY_KEYED,
    arguments_schema={
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": list(NOTE_KINDS)},
            "text": {"type": "string", "minLength": 1, "maxLength": MAX_NOTE_CHARS},
        },
        "required": ["kind", "text"],
        "additionalProperties": False,
    },
    description="Keep an observation, finding, decision or open question in the run's record. "
    "It does not deliver a result: the result goes in the finish summary. Use it for findings "
    "worth keeping, not for your working notes.",
    returns="the note's reference",
    limits=f"up to {MAX_NOTE_CHARS} characters per note",
)
DESCRIPTORS: Final = (RECORD_NOTE,)


def _handler(notebook: Notebook) -> Handler:
    def handle(context: Any, run: Any, step: Any, profile: Any, /) -> dict[str, Any] | None:
        arguments = getattr(step, "arguments", None)
        if not isinstance(arguments, Mapping):
            raise StepExecutionError("the action carries no arguments")
        key = str(getattr(step, "id", ""))
        kind, text = str(arguments["kind"]), str(arguments["text"])
        # A note identical to one already recorded adds nothing: it is not kept twice, and its
        # reference is the existing note's, so repeating it is no progress.
        same = next((n.key for n in notebook.notes() if (n.kind, n.text) == (kind, text)), None)
        if same is not None:
            return {"note": same}
        notebook.add(Note(key, kind, text))
        return {"note": key}

    return handle


def pack(notebook: Notebook) -> Pack:
    """The notes pack, keeping notes in ``notebook``."""
    return Pack(DESCRIPTORS, {"record_note": _handler(notebook)})
