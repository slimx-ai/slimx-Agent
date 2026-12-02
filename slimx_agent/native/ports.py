"""The small ports the native strategy needs from its host, and in-memory implementations.

Proposals become steps through the kernel's :class:`~slimx_agent.objective.ProposalSink` (one
owner for every strategy). Beside it:

- :class:`CheckpointStore` keeps the strategy's state between decisions and drives, so any
  process — or another agent — can continue the run.
- :class:`ObservationReader` reads back more of what an action produced, by the reference a
  capability handler put in its output references under :data:`OBSERVATION_REF`. It is optional:
  without it the strategy works from the bounded observation text the host supplies.
- A workspace probe (a callable returning a :class:`WorkspaceView`) lets the strategy check, at
  the start of a drive, which files it read are still as it read them. It is optional: without
  it the strategy forgets file contents between drives.

Dependency rule: the standard library and this package only.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from slimx_agent.objective import OBSERVATION_REF

__all__ = [
    "OBSERVATION_REF",
    "CheckpointStore",
    "MemoryCheckpoints",
    "MemoryObservations",
    "ObservationReader",
    "WorkspaceView",
]


@dataclass(frozen=True)
class WorkspaceView:
    """The workspace as the host sees it now: ``fingerprint``, a digest of the whole (the value
    a command's ``workspace`` output reference carries), and ``files``, the content digest of
    each file by path (``sha256:<hex>``, the value a ``read_file`` observation reports as
    ``sha256``)."""

    fingerprint: str
    files: Mapping[str, str] = field(default_factory=dict)


class CheckpointStore(Protocol):
    """The strategy's state for one run: a JSON-ready mapping, replaced whole on every save."""

    def load(self, run_id: str, /) -> Mapping[str, Any] | None: ...

    def save(self, run_id: str, state: Mapping[str, Any], /) -> None: ...


class ObservationReader(Protocol):
    """Reads stored observation content by reference. ``size`` is its length in characters;
    ``read`` returns ``length`` characters from ``offset`` (fewer at the end). An unknown
    reference raises ``KeyError``."""

    def size(self, ref: str, /) -> int: ...

    def read(self, ref: str, offset: int, length: int, /) -> str: ...


class MemoryCheckpoints:
    """A :class:`CheckpointStore` in memory (tests and short-lived hosts)."""

    def __init__(self) -> None:
        self._states: dict[str, dict[str, Any]] = {}

    def load(self, run_id: str, /) -> Mapping[str, Any] | None:
        state = self._states.get(run_id)
        return copy.deepcopy(state) if state is not None else None

    def save(self, run_id: str, state: Mapping[str, Any], /) -> None:
        self._states[run_id] = copy.deepcopy(dict(state))


class MemoryObservations:
    """An :class:`ObservationReader` that also stores content (``put``), in memory."""

    def __init__(self) -> None:
        self._items: dict[str, str] = {}

    def put(self, text: str, /) -> str:
        ref = f"obs-{len(self._items) + 1}"
        self._items[ref] = text
        return ref

    def size(self, ref: str, /) -> int:
        return len(self._items[ref])

    def read(self, ref: str, offset: int, length: int, /) -> str:
        return self._items[ref][offset : offset + length]
