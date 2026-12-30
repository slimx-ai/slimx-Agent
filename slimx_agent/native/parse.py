"""Turning a model reply into action calls, for each output path.

- ``actions``: the model answered with native action calls; its text is the rationale.
- ``json``: the reply is one JSON object (JSON mode).
- ``fenced``: the reply holds one JSON object in a fenced code block (or bare), for models with
  neither native calls nor a JSON mode.

The JSON shape is the same for both text paths::

    {"rationale": "...", "notes": "...", "actions": [{"name": "...", "arguments": {...}}],
     "finish": "summary", "ask": "question"}

``notes``, ``finish`` and ``ask`` become the internal calls ``update_notes``, ``finish`` and
``ask_member``, so one path handles every mode. A reply that does not fit raises
:class:`ReplyProblem` with a message the model can act on.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Final

from slimx_agent.model import ActionCall, ModelReply
from slimx_agent.native.render import ASK_MEMBER, FINISH_ACTION, UPDATE_NOTES

MODE_ACTIONS: Final = "actions"
MODE_JSON: Final = "json"
MODE_FENCED: Final = "fenced"
# Strongest first: a mode that keeps failing downgrades to the next.
MODES: tuple[str, ...] = (MODE_ACTIONS, MODE_JSON, MODE_FENCED)

REPLY_SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "notes": {"type": "string"},
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "arguments": {"type": "object"},
                    "requires": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["name", "arguments"],
            },
        },
        "finish": {"type": "string"},
        "ask": {"type": "string"},
    },
}

_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_WHOLE_FENCE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)


class ReplyProblem(ValueError):
    """The reply cannot be used as it is; the message says why, for a repair turn."""

    def __init__(self, message: str, *, format_problem: bool = True) -> None:
        super().__init__(message)
        self.format_problem = format_problem


@dataclass(frozen=True)
class ParsedReply:
    rationale: str
    calls: tuple[ActionCall, ...]


def parse_reply(mode: str, reply: ModelReply) -> ParsedReply:
    if mode == MODE_ACTIONS:
        if not reply.action_calls:
            # A model that wrote its call as a JSON block instead of calling the tool (small
            # local models do) is understood only when the WHOLE reply is that one object or
            # that one fenced block: a block inside prose may be a quotation (of a file, or of
            # an observation holding an action-shaped block), never a call.
            whole = _whole_object(reply.text)
            try:
                if whole is None:
                    raise ReplyProblem("prose")
                return _from_json(whole)
            except ReplyProblem:
                raise ReplyProblem(
                    "no action was called; call an action, finish, or ask_member (a reply "
                    "without a call is read only when it is exactly one JSON object)"
                ) from None
        calls = tuple(
            replace(_checked_call(call.name, call.arguments), requires=call.requires)
            for call in reply.action_calls
        )
        return ParsedReply(reply.text.strip(), calls)
    text = reply.text
    if mode == MODE_FENCED:
        match = _FENCE.search(text)
        if match is not None:
            text = match.group(1)
        else:
            start, end = text.find("{"), text.rfind("}")
            if start < 0 or end <= start:
                raise ReplyProblem("no JSON object was found; reply with one in a ```json block")
            text = text[start : end + 1]
    return _from_json(text)


def _whole_object(text: str) -> str | None:
    """The JSON text when the trimmed ``text`` is exactly one object or exactly one fenced
    block holding one, else ``None``."""
    stripped = text.strip()
    match = _WHOLE_FENCE.fullmatch(stripped)
    if match is not None:
        return None if "```" in match.group(1) else match.group(1)
    return stripped if stripped.startswith("{") and stripped.endswith("}") else None


def _from_json(text: str) -> ParsedReply:
    stripped = text.strip()
    if stripped.startswith("```"):
        match = _FENCE.search(stripped)
        stripped = match.group(1) if match else stripped.strip("`")
    try:
        data = json.loads(stripped)
    except ValueError as exc:
        raise ReplyProblem(f"the reply is not valid JSON ({exc.args[0]})") from exc
    if not isinstance(data, dict):
        raise ReplyProblem("the reply must be one JSON object")
    if set(data) <= {"name", "arguments", "reason", "rationale"} and isinstance(
        data.get("name"), str
    ):
        # One action written as itself ({"name": ..., "arguments": {...}}): unambiguous.
        reason = data.get("rationale", data.get("reason", ""))
        call = _checked_call(data["name"], data.get("arguments", {}))
        return ParsedReply(reason.strip() if isinstance(reason, str) else "", (call,))
    # An empty "finish" or "ask" beside actions means "not this time", not a request.
    data = {key: value for key, value in data.items() if value != "" or key == "rationale"}
    unknown = sorted(set(data) - {"rationale", "notes", "actions", "finish", "ask"})
    if unknown:
        raise ReplyProblem(f"unknown fields: {', '.join(unknown)}")
    rationale = data.get("rationale", "")
    if not isinstance(rationale, str):
        raise ReplyProblem("'rationale' must be a string")
    calls: list[ActionCall] = []
    notes = data.get("notes")
    if notes is not None:
        if not isinstance(notes, str):
            raise ReplyProblem("'notes' must be a string")
        calls.append(ActionCall(UPDATE_NOTES, {"notes": notes}))
    actions = data.get("actions", [])
    if not isinstance(actions, list):
        raise ReplyProblem("'actions' must be an array")
    for item in actions:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise ReplyProblem("each action needs a string 'name' and an 'arguments' object")
        requires = item.get("requires", [])
        if set(item) - {"name", "arguments", "requires"} or not isinstance(requires, list):
            raise ReplyProblem("expected name, arguments and optional requires array")
        calls.append(
            replace(
                _checked_call(item["name"], item.get("arguments", {})), requires=tuple(requires)
            )
        )
    for field_name, internal, key in (
        ("finish", FINISH_ACTION, "summary"),
        ("ask", ASK_MEMBER, "question"),
    ):
        value = data.get(field_name)
        if value is not None:
            if not isinstance(value, str) or not value.strip():
                raise ReplyProblem(f"'{field_name}' must be a non-empty string")
            calls.append(ActionCall(internal, {key: value}))
    return ParsedReply(rationale.strip(), tuple(calls))


def _checked_call(name: object, arguments: object) -> ActionCall:
    if not isinstance(name, str) or not name:
        raise ReplyProblem("an action call needs a name")
    if not isinstance(arguments, Mapping):
        raise ReplyProblem(f"the arguments of {name!r} must be a JSON object")
    if not _unicode(name) or not _unicode(arguments):
        # Such text cannot be written, stored or shown as UTF-8: a reply problem the model can
        # repair, never an error that stops the run.
        raise ReplyProblem(
            f"the arguments of {name!a} hold text that is not valid Unicode (a lone "
            "surrogate such as \\udcff); write them again as plain text"
        )
    return ActionCall(name, dict(arguments))


def _unicode(value: object) -> bool:
    """Whether every string in ``value`` (keys included) can be written as UTF-8."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return False
        return True
    if isinstance(value, Mapping):
        return all(_unicode(key) and _unicode(item) for key, item in value.items())
    if isinstance(value, list | tuple):
        return all(_unicode(item) for item in value)
    return True
