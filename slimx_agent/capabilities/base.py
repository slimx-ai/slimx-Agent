"""What every capability pack shares: the pack shape, the observation sink and redaction.

A handler keeps what it observed (a file's lines, a command's output) in an
:class:`ObservationSink` and names it in its output references under
:data:`~slimx_agent.native.ports.OBSERVATION_REF`; the host hands that text to the decider as
untrusted observation text, and a strategy reads more of it by reference. Before anything is
stored it passes through :func:`redact`, a best-effort mask for credentials of well-known shapes.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

from slimx_agent.actions import ActionCatalog, ActionDescriptor
from slimx_agent.native.ports import OBSERVATION_REF
from slimx_agent.tools import ToolRegistry

# A handler in the engine's positional shape: (handler context, run, step, profile).
type Handler = Callable[[Any, Any, Any, Any], dict[str, Any] | None]

# The most text one observation keeps; handlers bound their own output well below this.
MAX_OBSERVATION_CHARS: Final = 1_000_000


class ObservationSink(Protocol):
    """Stores observation text and returns its reference."""

    def put(self, text: str, /) -> str: ...


@dataclass(frozen=True)
class Pack:
    """Action descriptors and the handlers that carry them out, by action name."""

    descriptors: tuple[ActionDescriptor, ...]
    handlers: Mapping[str, Handler] = field(default_factory=dict)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(descriptor.name for descriptor in self.descriptors)

    def register(self, registry: ToolRegistry[Any, Any, Any, Any]) -> None:
        """Register every handler this pack carries (a pack may describe more than it runs)."""
        for name, handler in self.handlers.items():
            registry.register(name, handler)


def catalog_of(grants: Collection[str], *packs: Pack) -> ActionCatalog:
    """One catalog holding every pack's descriptors, in pack order."""
    return ActionCatalog(grants, [d for pack in packs for d in pack.descriptors])


_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
            re.DOTALL,
        ),
        "[redacted private key]",
    ),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"), "[redacted key]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[redacted key]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"), "[redacted token]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b"), "[redacted token]"),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"), "[redacted token]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"), "[redacted key]"),
    (re.compile(r"(?i)\b(authorization:\s*bearer\s+)[A-Za-z0-9._\-~+/]{12,}=*"), r"\1[redacted]"),
    (
        re.compile(
            r"(?i)\b([A-Z0-9_]*(?:SECRET|TOKEN|PASSWORD|PASSWD|API_KEY|APIKEY|ACCESS_KEY|"
            r"PRIVATE_KEY)[A-Z0-9_]*\s*[=:]\s*)(['\"]?)[^\s'\"]{6,}\2"
        ),
        r"\1\2[redacted]\2",
    ),
)


def redact(text: str) -> str:
    """``text`` with credentials of well-known shapes masked: private-key blocks, provider and
    cloud keys and tokens, bearer headers, and the value of a ``NAME=value`` whose name says
    secret, token, password or key. Best effort: a credential of another shape passes."""
    for pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


_SURROGATE = re.compile("[\ud800-\udfff]")


def safe_text(text: str) -> str:
    """``text`` with every lone surrogate (an undecodable file name, say) written as an escape
    (``\\udcff``), so it can always be encoded as UTF-8."""
    return _SURROGATE.sub(lambda match: f"\\u{ord(match.group()):04x}", text)


def observe(sink: ObservationSink, text: str, **refs: Any) -> dict[str, Any]:
    """Redact and store ``text`` (always encodable); the output references a handler returns."""
    stored = safe_text(redact(text))[:MAX_OBSERVATION_CHARS]
    return {OBSERVATION_REF: sink.put(stored), **refs}
