"""The boundary between source text and compact diagnostics about source text.

Hosts can compose ``source_text_problem`` with their own validation, then call it again on
the frozen arguments before mutation. It does not impose syntax, completeness or size rules.
Only whole reserved diagnostic/reference representations need explicit literal intent.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

OMITTED_TEXT_PREFIX = "[omitted_text]"
_HEX = re.compile(r"[0-9a-fA-F]{1,64}")
_LEGACY = re.compile(r"<\d+ (?:chars|characters) sha256:[0-9a-fA-F]{1,64}>")
_DIGEST = re.compile(r"sha256:[0-9a-fA-F]{1,64}")
_SOURCE_FIELDS = frozenset({"content", "old_text", "new_text"})


def text_summary(text: str) -> dict[str, Any]:
    """Diagnostic metadata, never a replacement value for a source argument."""
    return {
        "chars": len(text),
        "sha256": hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:12],
    }


def _summary(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"chars", "sha256"}
        and type(value["chars"]) is int
        and value["chars"] >= 0
        and isinstance(value["sha256"], str)
        and _HEX.fullmatch(value["sha256"]) is not None
    )


def _reference_only(text: str) -> bool:
    stripped = text.strip()
    if (
        stripped.startswith(OMITTED_TEXT_PREFIX)
        or _LEGACY.fullmatch(stripped)
        or _DIGEST.fullmatch(stripped)
    ):
        return True
    if not stripped.startswith("{"):
        return False
    try:
        value = json.loads(stripped)
    except (ValueError, RecursionError):
        return False
    if _summary(value):
        return True
    if not isinstance(value, dict):
        return False
    # Older checkpoints kept summaries under the original argument names. Recognize the
    # complete legacy envelope only when every source field is diagnostic, never mixed data.
    source_fields = _SOURCE_FIELDS.intersection(value)
    if (
        source_fields
        and set(value) <= _SOURCE_FIELDS | {"path", "replace_all", "literal_text"}
        and all(
            isinstance(value[field], str) and _LEGACY.fullmatch(value[field].strip())
            for field in source_fields
        )
    ):
        return True
    if value and all(_summary(item) for item in value.values()):
        return True
    # A complete rendering envelope, or its omitted-text member copied by itself. Neither
    # contains source bytes. Additional application fields make ordinary JSON source.
    omitted = value.get("omitted_text")
    arguments = value.get("arguments", {})
    if (
        set(value) <= {"arguments", "omitted_text"}
        and isinstance(arguments, dict)
        and not _SOURCE_FIELDS.intersection(arguments)
        and isinstance(omitted, dict)
        and omitted
        and all(_summary(item) for item in omitted.values())
    ):
        return True
    return set(value) == {"observation"} and isinstance(value["observation"], str)


def source_text_problem(
    arguments: Mapping[str, Any], *, fields: Sequence[str] = ("content",)
) -> str | None:
    """Explain a reserved diagnostic used as source, unless ``literal_text is True``.

    Schema validation owns missing or non-string fields and the flag's boolean type. Hosts
    validate ``content`` for writes and ``old_text``/``new_text`` for exact edits. The escape
    also permits matching an actual historical marker in a corrupted file to repair it.
    Embedded examples in code or prose are ordinary source and need no escape.
    """
    if arguments.get("literal_text") is True:
        return None
    for field in fields:
        value = arguments.get(field)
        if isinstance(value, str) and _reference_only(value):
            return (
                f"{field} is diagnostic/reference-only text, not source text. Supply the actual "
                "text (read_file for current source; read_observation for retained text). "
                "Use literal_text=true only to intentionally write or match this literal text."
            )
    return None
