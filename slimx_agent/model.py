"""The model port: how a strategy reaches a language model without owning any transport.

A strategy (such as :class:`slimx_agent.native.NativeDecider`) hands a :class:`ModelRequest` —
messages plus the schemas of the actions it may call — to a :class:`ModelPort` and gets back a
:class:`ModelReply`: text and/or action calls, plus the provider's token usage. The port is
provider-neutral and carries no transport: a host binds it to its own governed adapter (privacy
gateway, provider profiles, usage ledger), and the optional ``[slimx]`` extra binds it to the SlimX
model layer for standalone use.

Rules every binding follows:

- :class:`ModelCapabilities` says what the bound model can do (native action calls, a JSON mode,
  its context size). A strategy adapts to these flags, never to model names.
- :class:`ModelUsage` distinguishes "not reported by the provider" (``None``) from zero.
- ``ModelRequest.purpose`` says why a call is made (decide, repair, reflect, compress), so a host
  can attribute every call.
- A port may refuse a call (privacy, budget) with :class:`ModelRefused`; a strategy turns that
  into a ``blocked`` decision, never a retry. Retrying a transport failure is the port owner's
  job: a strategy lets any other exception propagate.

Dependency rule: the standard library and this package only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

from slimx_agent.actions import finite_number

# Why a model call is made (``ModelRequest.purpose``).
PURPOSE_DECIDE: Final = "decide"
PURPOSE_REPAIR: Final = "repair"
PURPOSE_REFLECT: Final = "reflect"
PURPOSE_COMPRESS: Final = "compress"
PURPOSES: frozenset[str] = frozenset(
    {PURPOSE_DECIDE, PURPOSE_REPAIR, PURPOSE_REFLECT, PURPOSE_COMPRESS}
)

# Message roles a request may carry.
ROLE_SYSTEM: Final = "system"
ROLE_USER: Final = "user"
ROLE_ASSISTANT: Final = "assistant"
ROLES: frozenset[str] = frozenset({ROLE_SYSTEM, ROLE_USER, ROLE_ASSISTANT})


class ModelRefused(Exception):
    """The port declined the call; nothing is retried. ``limit`` names the budget behind a
    refusal (``model_calls``, ``tokens``, ``cost``): the strategy then stops the run as a budget
    pause naming it (:class:`~slimx_agent.objective.DeciderBudgetExhausted`). Without one (a
    privacy rule, say) the strategy turns it into a ``blocked`` decision for a member."""

    def __init__(self, reason: str, *, limit: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.limit = limit


@dataclass(frozen=True)
class ModelCapabilities:
    """What the bound model supports. ``native_actions``: it takes action schemas as tools and
    answers with structured action calls. ``json_mode``: it can be held to a JSON reply.
    ``context_tokens``: a known window, or None for provider-managed capacity.
    ``max_output_tokens``: a reply ceiling (None: the binding's provider default).
    ``input_budget_tokens``: an administrative input bound, not a model capacity claim.
    A host can supply exact request fitting to NativeDecider. Final send admission remains
    the host's responsibility."""

    native_actions: bool = False
    json_mode: bool = False
    context_tokens: int | None = 8192
    max_output_tokens: int | None = None
    input_budget_tokens: int | None = None

    def __post_init__(self) -> None:
        tokens: object = self.context_tokens
        if tokens is not None and (
            isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1024
        ):
            raise ValueError("context_tokens must be an integer of at least 1024 or None")
        allowance = self.input_budget_tokens
        if allowance is not None and (type(allowance) is not int or allowance < 1):
            raise ValueError("input_budget_tokens must be a positive integer or None")
        if tokens is None and allowance is None:
            raise ValueError("unknown context requires an explicit input_budget_tokens")
        limit: object = self.max_output_tokens
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
        ):
            raise ValueError("max_output_tokens must be a positive integer or None")


@dataclass(frozen=True)
class ModelMessage:
    """One message: ``system``, ``user`` or ``assistant`` text."""

    role: str
    text: str

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"unknown message role {self.role!r}")
        if not isinstance(self.text, str):
            raise TypeError("message text must be a string")


@dataclass(frozen=True)
class ActionSpec:
    """An action the model may call: its name, what it is for, and its input JSON schema."""

    name: str
    description: str
    input_schema: Mapping[str, Any]


@dataclass(frozen=True)
class ActionCall:
    """One action the model asked for. ``call_id`` is the provider's identifier, if any."""

    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    call_id: str = ""
    requires: tuple[int, ...] = ()


@dataclass(frozen=True)
class ModelUsage:
    """Token and cost usage of one call. ``None`` means the provider did not report it, which is
    not the same as zero. Values are non-negative."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    cost: float | None = None

    def __post_init__(self) -> None:
        for name in ("input_tokens", "output_tokens"):
            value: object = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer or None")
        if self.cost is not None:
            number = finite_number(self.cost)
            if number is None or number < 0:
                raise ValueError("cost must be a finite non-negative number or None")
            object.__setattr__(self, "cost", number)

    @property
    def reported(self) -> bool:
        """Whether the provider reported anything at all."""
        return not (self.input_tokens is None and self.output_tokens is None and self.cost is None)


@dataclass(frozen=True)
class ModelRequest:
    """One call: why it is made, the messages, the actions on offer (passed as tools when the
    model takes them natively), an optional JSON schema the reply must follow (JSON mode), and
    an optional output-length cap. When ``output_reservation`` is true the cap is an
    assembly estimate. A host that fits the final request may reclaim more reply space
    within the binding's ceiling and all applicable limits. Other hosts can keep the cap."""

    purpose: str
    messages: tuple[ModelMessage, ...]
    actions: tuple[ActionSpec, ...] = ()
    reply_schema: Mapping[str, Any] | None = None
    max_output_tokens: int | None = None
    output_reservation: bool = False

    def __post_init__(self) -> None:
        if type(self.output_reservation) is not bool:
            raise ValueError("output_reservation must be a boolean")
        if self.output_reservation and (
            type(self.max_output_tokens) is not int or self.max_output_tokens < 1
        ):
            raise ValueError("an output reservation needs a positive integer max_output_tokens")
        if self.purpose not in PURPOSES:
            raise ValueError(f"unknown request purpose {self.purpose!r}")
        if not self.messages:
            raise ValueError("a request needs at least one message")


@dataclass(frozen=True)
class ModelReply:
    """What the model answered: text, action calls (models with native action calls), the
    provider's usage, and why it stopped (``end``, ``length``, ``actions`` or empty when
    unknown)."""

    text: str = ""
    action_calls: tuple[ActionCall, ...] = ()
    usage: ModelUsage = field(default_factory=ModelUsage)
    stop: str = ""


class ModelPort(Protocol):
    """A bound model. ``complete`` may raise :class:`ModelRefused`; any other exception is a
    transport or provider failure its owner already retried as it saw fit."""

    @property
    def capabilities(self) -> ModelCapabilities: ...

    def complete(self, request: ModelRequest, /) -> ModelReply: ...
