"""The [slimx] model adapter, against stand-in slimx types and a fake client (no provider)."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from slimx_agent.adapters import slimx_model
from slimx_agent.adapters.slimx_model import SlimxKit, SlimxModel, SlimxUnavailable
from slimx_agent.model import (
    ActionSpec,
    ModelCapabilities,
    ModelMessage,
    ModelRefused,
    ModelRequest,
)


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass
class ChatRequest:
    model: str
    messages: list[Message]
    temperature: float | None = None
    max_tokens: int | None = None
    response_format: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Any


@dataclass
class Client:
    results: list[Any]
    seen: list[tuple[ChatRequest, list[ToolSpec], str]] = field(default_factory=list)

    def chat(self, request: ChatRequest, *, tools: list[ToolSpec], tool_runtime: str) -> Any:
        self.seen.append((request, tools, tool_runtime))
        return self.results.pop(0)


KIT = SlimxKit(Message, ChatRequest, ToolSpec)
CAPS = ModelCapabilities(native_actions=True, json_mode=True)


def _request(**fields: Any) -> ModelRequest:
    return ModelRequest(
        "decide",
        (ModelMessage("system", "rules"), ModelMessage("user", "go")),
        **fields,
    )


def _result(**fields: Any) -> Any:
    values = {"text": "", "tool_calls": [], "usage": None, "finish_reason": None, **fields}
    return SimpleNamespace(**values)


def test_requests_carry_messages_actions_as_inert_tools_and_json_mode():
    client = Client([_result(text="ok", finish_reason="stop")])
    model = SlimxModel(client, model="m1", capabilities=CAPS, temperature=0.1, kit=KIT)
    spec = ActionSpec("read_file", "Read a file.", {"type": "object"})
    reply = model.complete(
        _request(actions=(spec,), reply_schema={"type": "object"}, max_output_tokens=99)
    )
    request, tools, runtime = client.seen[0]
    assert runtime == "none" and request.model == "m1" and request.temperature == 0.1
    assert [(m.role, m.content) for m in request.messages] == [("system", "rules"), ("user", "go")]
    assert request.response_format == "json_object" and request.max_tokens == 99
    assert [(t.name, t.description, t.parameters) for t in tools] == [
        ("read_file", "Read a file.", {"type": "object"})
    ]
    with pytest.raises(RuntimeError, match="never lets"):
        tools[0].fn(path="x")
    assert reply.text == "ok" and reply.stop == "end" and not reply.usage.reported
    assert model.capabilities is CAPS and model.calls == 1


def test_replies_map_tool_calls_usage_and_stop_reasons():
    calls = [
        SimpleNamespace(id="c1", name="read_file", arguments={"path": "a"}),
        SimpleNamespace(id=None, name="broken", arguments="{not json"),
    ]
    usage = SimpleNamespace(prompt_tokens=12, completion_tokens=0)
    client = Client(
        [
            _result(text=None, tool_calls=calls, usage=usage, finish_reason="tool_calls"),
            _result(
                usage=SimpleNamespace(prompt_tokens=-1, completion_tokens=True), finish_reason="odd"
            ),
        ]
    )
    model = SlimxModel(client, model="m", capabilities=CAPS, kit=KIT)
    reply = model.complete(_request())
    assert [(c.name, dict(c.arguments), c.call_id) for c in reply.action_calls] == [
        ("read_file", {"path": "a"}, "c1"),
        ("broken", {}, ""),
    ]
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (12, 0)
    assert reply.usage.reported and reply.stop == "actions" and reply.text == ""
    odd = model.complete(_request())
    assert odd.usage.input_tokens is None and odd.usage.output_tokens is None
    assert odd.stop == "" and client.seen[1][0].response_format is None


def test_a_call_cap_refuses_cleanly_instead_of_calling():
    client = Client([_result(text="one")])
    model = SlimxModel(client, model="m", capabilities=CAPS, max_calls=1, kit=KIT)
    model.complete(_request())
    with pytest.raises(ModelRefused, match="cap of 1 model calls"):
        model.complete(_request())
    assert len(client.seen) == 1


def test_construction_is_checked():
    with pytest.raises(ValueError, match="model name"):
        SlimxModel(Client([]), model=" ", capabilities=CAPS, kit=KIT)
    with pytest.raises(ValueError, match="max_calls"):
        SlimxModel(Client([]), model="m", capabilities=CAPS, max_calls=0, kit=KIT)


def test_from_provider_reads_declared_capabilities_and_builds_a_client(monkeypatch):
    made: dict[str, Any] = {}

    class FakeSlimx:
        Message, ChatRequest, ToolSpec = Message, ChatRequest, ToolSpec

        @staticmethod
        def describe_provider(name: str) -> dict[str, Any]:
            return {"name": name, "tools": False, "structured_output": True}

        @staticmethod
        def get_provider(name: str) -> str:
            return f"provider:{name}"

        @staticmethod
        def Client(provider: str, **options: Any) -> Client:
            made.update(provider=provider, **options)
            return Client([_result(text="hi")])

    monkeypatch.setitem(sys.modules, "slimx", FakeSlimx)
    model = SlimxModel.from_provider(
        "ollama", "qwen", context_tokens=4096, max_output_tokens=512, max_calls=3, timeout=9.0
    )
    assert model.capabilities == ModelCapabilities(
        native_actions=False, json_mode=True, context_tokens=4096, max_output_tokens=512
    )
    # No transport retries: one call through the port is one request to the provider.
    assert made == {"provider": "provider:ollama", "timeout": 9.0, "retries": 0}
    assert model.complete(_request()).text == "hi"
    assert slimx_model.slimx_kit() == SlimxKit(Message, ChatRequest, ToolSpec)


def test_a_missing_library_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "slimx", None)
    with pytest.raises(SlimxUnavailable, match=r"slimx-agent\[slimx\]"):
        slimx_model.slimx_kit()
    model = SlimxModel(Client([]), model="m", capabilities=CAPS)
    with pytest.raises(SlimxUnavailable):
        model.complete(_request())
