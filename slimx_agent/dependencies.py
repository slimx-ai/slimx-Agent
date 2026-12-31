"""Success dependencies of an explicitly annotated batch, version 1.

Positions count external actions in a single proposal, starting at one. Once IDs
are allocated only stable step IDs cross a persistence or transport boundary.
There is one list for every member, including independent actions. The decision,
pending rows and journal must agree before the first effect and after recovery.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

type Edges = tuple[tuple[str, ...], ...]


def validate_positions(positions: Sequence[tuple[int, ...]]) -> None:
    for index, required in enumerate(positions, 1):
        if (
            not isinstance(required, tuple)
            or any(type(p) is not int or not 1 <= p < index for p in required)
            or len(required) != len(set(required))
        ):
            raise ValueError("requires must name unique earlier external action positions")


def bind(ids: Sequence[str], positions: Sequence[tuple[int, ...]]) -> Edges:
    validate_positions(positions)
    if len(ids) != len(positions) or len(set(ids)) != len(ids):
        raise ValueError("dependency batch must have distinct action IDs")
    return tuple(tuple(ids[index - 1] for index in required) for required in positions)


def decode(ids: Sequence[str], wire: object) -> Edges:
    """Reject missing members, unknown IDs, self, forward, duplicate or cyclic edges."""
    if not isinstance(wire, list) or not ids or len(ids) != len(wire) or len(ids) != len(set(ids)):
        raise ValueError("incomplete dependency batch")
    earlier: set[str] = set()
    edges: list[tuple[str, ...]] = []
    for key, row in zip(ids, wire, strict=True):
        if (
            not isinstance(row, list)
            or any(not isinstance(item, str) or item not in earlier for item in row)
            or len(set(row)) != len(row)
        ):
            raise ValueError("invalid action dependency")
        earlier.add(key)
        edges.append(tuple(row))
    if not any(edges):
        raise ValueError("empty dependency declaration")
    return tuple(edges)


def matches(actions: Sequence[Any], edges: Edges | None) -> bool:
    stored = [getattr(row, "requires_v1", None) for row in actions]
    if edges is None:
        return all(value is None for value in stored)
    try:
        return decode([str(row.id) for row in actions], stored) == edges
    except ValueError:
        return False
