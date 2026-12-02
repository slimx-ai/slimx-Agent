"""A :class:`~slimx_agent.model.ModelPort` over the ``slimx`` library (the ``[slimx]`` extra).

:meth:`SlimxModel.from_provider` needs only a provider name, a model name and the provider's own
credential variable, which ``slimx`` reads (for example ``OPENAI_API_KEY``); SlimX-Agent never
reads or stores it. The provider's declared capabilities (``tools``, ``structured_output``)
become the port's: native action calls and JSON mode. Actions are offered as tools that the
library never runs (``tool_runtime="none"``): the engine alone dispatches them, under the
mandate.

Transport retries are off by default (``retries=0``): one call through this port is one request
to the provider, so the run's model-call budget and its journal match the provider's log. A host
that turns them on (``retries``) accepts that one recorded call may be several requests. The
strategy adds none. ``timeout`` is the ``slimx`` client's own and may bound each read rather
than the whole reply; the reference host adds a hard total deadline per call
(:class:`~slimx_agent.reference.state.DeadlineModel`). ``max_calls`` caps the calls this port
makes: past it the port raises :class:`~slimx_agent.model.ModelRefused`, which pauses the run
cleanly.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from slimx_agent.model import (
    ActionCall,
    ModelCapabilities,
    ModelRefused,
    ModelReply,
    ModelRequest,
    ModelUsage,
)

INSTALL_HINT = "the slimx adapter needs the slimx library: pip install 'slimx-agent[slimx]'"


class SlimxUnavailable(ImportError):
    """The ``slimx`` library is not installed."""


@dataclass(frozen=True)
class SlimxKit:
    """The ``slimx`` types requests are built from: the library's own, or stand-ins in tests."""

    message: Any
    chat_request: Any
    tool_spec: Any


def _slimx() -> Any:
    try:
        return importlib.import_module("slimx")
    except ImportError as exc:
        raise SlimxUnavailable(INSTALL_HINT) from exc


def slimx_kit() -> SlimxKit:
    slimx = _slimx()
    return SlimxKit(slimx.Message, slimx.ChatRequest, slimx.ToolSpec)


def _never_run(**_arguments: Any) -> None:
    raise RuntimeError("SlimX-Agent never lets the model library run an action")


def _count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


class SlimxModel:
    """A model port over a ``slimx`` client (anything with ``chat(request, tools=,
    tool_runtime=)`` returning a ``slimx`` result)."""

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        capabilities: ModelCapabilities,
        temperature: float | None = None,
        max_calls: int | None = None,
        kit: SlimxKit | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("a model name is required")
        if max_calls is not None and max_calls < 1:
            raise ValueError("max_calls must be a positive integer or None")
        self._client = client
        self._model = model
        self._capabilities = capabilities
        self._temperature = temperature
        self._max_calls = max_calls
        self._kit = kit
        self.calls = 0

    @classmethod
    def from_provider(
        cls,
        provider: str,
        model: str,
        *,
        context_tokens: int = 8192,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        max_calls: int | None = None,
        timeout: float = 120.0,
        retries: int = 0,
    ) -> SlimxModel:
        """A port for ``model`` at ``provider``; ``slimx`` reads the provider's credential
        variable. The provider's capabilities are read without a network call."""
        slimx = _slimx()
        described = slimx.describe_provider(provider)
        client = slimx.Client(slimx.get_provider(provider), timeout=timeout, retries=retries)
        capabilities = ModelCapabilities(
            native_actions=bool(described.get("tools")),
            json_mode=bool(described.get("structured_output")),
            context_tokens=context_tokens,
            max_output_tokens=max_output_tokens,
        )
        return cls(
            client,
            model=model,
            capabilities=capabilities,
            temperature=temperature,
            max_calls=max_calls,
            kit=SlimxKit(slimx.Message, slimx.ChatRequest, slimx.ToolSpec),
        )

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    def complete(self, request: ModelRequest) -> ModelReply:
        if self._max_calls is not None and self.calls >= self._max_calls:
            raise ModelRefused(
                f"the cap of {self._max_calls} model calls of this port is reached",
                limit="model_calls",
            )
        kit = self._kit or slimx_kit()
        self.calls += 1
        messages = [kit.message(message.role, message.text) for message in request.messages]
        tools = [
            kit.tool_spec(
                name=spec.name,
                description=spec.description,
                parameters=dict(spec.input_schema),
                fn=_never_run,
            )
            for spec in request.actions
        ]
        chat = kit.chat_request(
            model=self._model,
            messages=messages,
            temperature=self._temperature,
            max_tokens=request.max_output_tokens,
            response_format="json_object" if request.reply_schema is not None else None,
        )
        result = self._client.chat(chat, tools=tools, tool_runtime="none")
        usage = getattr(result, "usage", None)
        calls = tuple(
            ActionCall(
                str(call.name),
                dict(call.arguments) if isinstance(call.arguments, Mapping) else {},
                str(getattr(call, "id", "") or ""),
            )
            for call in (getattr(result, "tool_calls", None) or ())
        )
        return ModelReply(
            str(getattr(result, "text", "") or ""),
            calls,
            ModelUsage(
                input_tokens=_count(getattr(usage, "prompt_tokens", None)),
                output_tokens=_count(getattr(usage, "completion_tokens", None)),
            ),
            _STOPS.get(str(getattr(result, "finish_reason", "") or "").lower(), ""),
        )


# Provider finish reasons, as the port's stop reasons (anything else is unknown: empty).
_STOPS: dict[str, str] = {
    "stop": "end",
    "end_turn": "end",
    "stop_sequence": "end",
    "tool_calls": "actions",
    "tool_use": "actions",
    "function_call": "actions",
    "length": "length",
    "max_tokens": "length",
}
