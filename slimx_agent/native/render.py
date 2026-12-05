"""Rendering the strategy's view of the world into model text: action cards, effects, excerpts.

Everything here is deterministic and model-agnostic. Text that came from tools is labelled as
data; descriptions come from the :class:`~slimx_agent.actions.ActionDescriptor`.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Final

from slimx_agent.actions import ActionDescriptor, EffectLevel
from slimx_agent.model import ActionSpec
from slimx_agent.source_text import OMITTED_TEXT_PREFIX, text_summary

# Strategy-internal actions: answered by the strategy itself, never dispatched (L0: they read
# only what the strategy already holds, or end the turn).
UPDATE_NOTES: Final = "update_notes"
READ_OBSERVATION: Final = "read_observation"
DESCRIBE_ACTION: Final = "describe_action"
FINISH_ACTION: Final = "finish"
ASK_MEMBER: Final = "ask_member"
INTERNAL_ACTIONS: frozenset[str] = frozenset(
    {UPDATE_NOTES, READ_OBSERVATION, DESCRIBE_ACTION, FINISH_ACTION, ASK_MEMBER}
)
# The largest slice ``read_observation`` returns in one call.
MAX_READ_CHARS: Final = 16_000
# What a finish summary is, said wherever finishing is described: in full in the rules, and
# briefly on the finish card and in every reply format. It is how a result reaches the people
# who set the objective.
RESULT_TEXT: Final = (
    "The finish summary is the result the people who set the objective read: when the objective "
    "asks for an answer or a report rather than a change, finishing with the answer in the "
    "summary is how it is delivered; notes are working memory and are not delivered as the "
    "result."
)
RESULT_SHORT: Final = (
    "The summary is the result the people who set the objective read (the answer, when one is "
    "asked for)."
)

_EFFECTS: Mapping[EffectLevel, str] = {
    EffectLevel.L0: "reads or reasons inside this run only",
    EffectLevel.L1: "reads configured or remote sources, or computes in isolation",
    EffectLevel.L2: "changes this run's own working copy or artifacts",
    EffectLevel.L3: "changes what other people see; a member is asked first",
    EffectLevel.L4: "changes an external system; a member is asked first",
    EffectLevel.L5: "never runs without a member",
}

_INTERNAL_SPECS: tuple[ActionSpec, ...] = (
    ActionSpec(
        UPDATE_NOTES,
        "Replace your working notes (plan, hypotheses, findings, what is left). Keep them short.",
        {
            "type": "object",
            "properties": {"notes": {"type": "string"}},
            "required": ["notes"],
            "additionalProperties": False,
        },
    ),
    ActionSpec(
        READ_OBSERVATION,
        "Read more of an earlier observation by its reference: a slice (offset, length) or the "
        "lines containing a pattern.",
        {
            "type": "object",
            "properties": {
                "ref": {"type": "string"},
                "offset": {"type": "integer", "minimum": 0},
                "length": {"type": "integer", "minimum": 1, "maximum": MAX_READ_CHARS},
                "pattern": {"type": "string"},
            },
            "required": ["ref"],
            "additionalProperties": False,
        },
    ),
    ActionSpec(
        DESCRIBE_ACTION,
        "Show the full description and input schema of an action listed in the index.",
        {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": False,
        },
    ),
    ActionSpec(
        FINISH_ACTION,
        "Finish: the objective is met. The host verifies before the run completes. " + RESULT_SHORT,
        {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
            "additionalProperties": False,
        },
    ),
    ActionSpec(
        ASK_MEMBER,
        "Stop and ask a member when you cannot continue without them (ambiguity, missing "
        "authority, a consequential choice).",
        {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
            "additionalProperties": False,
        },
    ),
)


def internal_specs() -> tuple[ActionSpec, ...]:
    return _INTERNAL_SPECS


def effect_text(descriptor: ActionDescriptor) -> str:
    """The action's effect in plain words, from its declared level (and whether it derives a
    lower one from its arguments)."""
    text = _EFFECTS[descriptor.level]
    if descriptor.derive is not None:
        text = f"depends on its arguments, up to: {text}"
    if descriptor.per_use_consent:
        text += "; each use needs consent unless pre-approved"
    return text


def compact_schema(schema: Mapping[str, Any]) -> str:
    return json.dumps(schema, sort_keys=True, separators=(",", ":"), default=str)


def action_card(descriptor: ActionDescriptor) -> str:
    """Everything a model needs to use one action, on a few lines."""
    lines = [f"- {descriptor.name}: {descriptor.summary}", f"  effect: {effect_text(descriptor)}"]
    if descriptor.returns:
        lines.append(f"  returns: {descriptor.returns}")
    if descriptor.limits:
        lines.append(f"  limits: {descriptor.limits}")
    lines.append(f"  input: {compact_schema(descriptor.arguments_schema)}")
    return "\n".join(lines)


def index_line(descriptor: ActionDescriptor) -> str:
    summary = clip(descriptor.summary, 100)
    return f"- {descriptor.name}: {summary} (call {DESCRIBE_ACTION} for its input)"


def weighted_size(text: str, chars_per_token: float = 3.0) -> int:
    """``text``'s size in the context budget's units: characters, at ``chars_per_token`` per
    token. A character outside ASCII counts as a whole token (``chars_per_token`` characters),
    since CJK text and emoji take about a token per character or more."""
    if text.isascii():
        return len(text)
    wide = len(text) - len(text.encode("ascii", "ignore"))
    return len(text) + math.ceil(wide * (chars_per_token - 1))


def spec_size(spec: ActionSpec, chars_per_token: float = 3.0) -> int:
    """What one declared tool adds to a request, in the budget's units (:func:`weighted_size`):
    its name, its description and its input schema (as JSON, where a character outside ASCII
    is escaped)."""
    return (
        weighted_size(spec.name, chars_per_token)
        + weighted_size(spec.description, chars_per_token)
        + len(json.dumps(spec.input_schema))
    )


def action_spec(descriptor: ActionDescriptor) -> ActionSpec:
    """The action as a native tool: its description carries effect, returns and limits, and its
    input gains a required short ``reason`` (people follow the work by it). The strategy strips
    the reason before the action is proposed: it never reaches a handler. An action whose own
    input already has a ``reason`` keeps its schema unchanged."""
    parts = [descriptor.summary, f"Effect: {effect_text(descriptor)}."]
    if descriptor.returns:
        parts.append(f"Returns: {descriptor.returns}.")
    if descriptor.limits:
        parts.append(f"Limits: {descriptor.limits}.")
    schema = dict(descriptor.arguments_schema)
    properties = dict(schema.get("properties") or {})
    if REASON_ARGUMENT not in properties:
        properties[REASON_ARGUMENT] = {
            "type": "string",
            "maxLength": 200,
            "description": "why this action, in one short sentence",
        }
        schema["properties"] = properties
        schema["required"] = [*schema.get("required", []), REASON_ARGUMENT]
    return ActionSpec(descriptor.name, " ".join(parts), schema)


def takes_reason(descriptor: ActionDescriptor) -> bool:
    """Whether ``reason`` is the action's own argument (then it is not the strategy's)."""
    properties = descriptor.arguments_schema.get("properties") or {}
    return REASON_ARGUMENT in properties


_WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> set[str]:
    return {word for word in _WORD.findall(text.lower()) if len(word) > 2}


def rank_actions(
    descriptors: Sequence[ActionDescriptor], focus: str, recent: Iterable[str]
) -> list[ActionDescriptor]:
    """Most relevant first: recently used actions, then by word overlap with the focus text
    (objective, notes, latest observations), then catalog order."""
    wanted = _words(focus)
    recently = {name: index for index, name in enumerate(recent)}

    def score(item: tuple[int, ActionDescriptor]) -> tuple[int, int, int]:
        position, descriptor = item
        overlap = len(wanted & _words(f"{descriptor.name} {descriptor.summary}"))
        return (0 if descriptor.name in recently else 1, -overlap, position)

    return [descriptor for _position, descriptor in sorted(enumerate(descriptors), key=score)]


def excerpt(text: str, limit: int) -> str:
    """``text`` whole when it fits, else its head and tail around an omission marker."""
    if len(text) <= limit:
        return text
    head = max(limit * 3 // 5, 1)
    tail = max(limit - head, 1)
    omitted = len(text) - head - tail
    return f"{text[:head]}\n[... {omitted} characters omitted ...]\n{text[-tail:]}"


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: max(limit - 1, 0)] + "…"


# The short reason the strategy asks for with every action (stripped before proposing).
REASON_ARGUMENT: Final = "reason"

# Arguments that carry content an action writes: shown by size and digest only.
CONTENT_ARGUMENTS: Final = frozenset({"content", "old_text", "new_text"})
_LONG_ARGUMENT: Final = 80


def arguments_text(arguments: Mapping[str, Any], limit: int = 160) -> str:
    """The arguments for the log, a title or the transcript: written content (``content``,
    ``old_text``, ``new_text``) and any long string appear by size and digest, never verbatim,
    so a checkpoint or a step title never holds what an action writes."""
    shown, omitted = {}, {}
    for key, value in arguments.items():
        if isinstance(value, str) and (key in CONTENT_ARGUMENTS or len(value) > _LONG_ARGUMENT):
            omitted[str(key)] = text_summary(value)
        else:
            shown[str(key)] = value
    if omitted:
        # A summary lives outside the arguments: it can never look like writable content.
        shown = {"arguments": shown, "omitted_text": omitted}
        # Clipping JSON must not erase its diagnostic identity. Keep the reserved tag whole,
        # including in titles; callers need room for at least that tag.
        if limit < len(OMITTED_TEXT_PREFIX):
            raise ValueError("argument summary limit cannot hold the omitted-text tag")
        room = limit - len(OMITTED_TEXT_PREFIX)
        body = " " + json.dumps(shown, sort_keys=True, default=str)
        return OMITTED_TEXT_PREFIX + (clip(body, room) if room else "")
    return clip(json.dumps(shown, sort_keys=True, default=str), limit)
