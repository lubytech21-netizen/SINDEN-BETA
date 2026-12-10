"""Provider-independent model request, response and tool-call contracts."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol


class FrozenJSONMapping(Mapping):
    """Immutable JSON mapping with safe deepcopy behavior."""

    __slots__ = ("_data",)

    def __init__(self, values):
        object.__setattr__(
            self,
            "_data",
            MappingProxyType(dict(values)),
        )

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __setattr__(self, name, value):
        raise TypeError("FrozenJSONMapping is immutable.")

    def __deepcopy__(self, memo):
        return self


def _freeze_json(value):
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("JSON object keys must be strings.")
        return FrozenJSONMapping({
            key: _freeze_json(item)
            for key, item in value.items()
        })

    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float) and math.isfinite(value):
        return value

    raise ValueError(
        f"Unsupported JSON value: {type(value).__name__}"
    )


def _thaw_json(value):
    if isinstance(value, Mapping):
        return {
            key: _thaw_json(item)
            for key, item in value.items()
        }

    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]

    return value


@dataclass(frozen=True)
class ToolDefinition:
    """Public tool description exposed to a model.

    This contract deliberately excludes executable handlers and
    trusted security metadata.
    """

    name: str
    description: str
    input_schema: dict[str, Any]

    def __post_init__(self):
        for field_name in ("name", "description"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} is required.")

        if not isinstance(self.input_schema, dict):
            raise ValueError("input_schema must be a dictionary.")

        if self.input_schema.get("type") != "object":
            raise ValueError("Tool schema must have type 'object'.")

        frozen = _freeze_json(self.input_schema)
        object.__setattr__(self, "input_schema", frozen)

    def to_dict(self):
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": _thaw_json(self.input_schema),
        }


@dataclass(frozen=True)
class ToolCall:
    """A model-proposed tool invocation, not an execution permission."""

    id: str
    name: str
    arguments: dict[str, Any]

    def __post_init__(self):
        for field_name in ("id", "name"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"ToolCall {field_name} is required.")

        if not isinstance(self.arguments, dict):
            raise ValueError("ToolCall arguments must be an object.")

        frozen = _freeze_json(self.arguments)
        object.__setattr__(self, "arguments", frozen)

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "arguments": _thaw_json(self.arguments),
        }


@dataclass(frozen=True)
class ModelRequest:
    messages: tuple[dict[str, Any], ...]
    max_tokens: int = 1024
    temperature: float = 0.7
    metadata: dict[str, Any] = field(default_factory=dict)
    tools: tuple[ToolDefinition, ...] = ()

    def __post_init__(self):
        if not self.messages:
            raise ValueError("messages cannot be empty")

        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")

        if not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")

        if any(not isinstance(message, dict) for message in self.messages):
            raise TypeError("Each message must be a dictionary")

        tools = tuple(self.tools)
        if any(not isinstance(tool, ToolDefinition) for tool in tools):
            raise TypeError("Every tool must be a ToolDefinition.")

        names = [tool.name for tool in tools]
        if len(names) != len(set(names)):
            raise ValueError("Tool names must be unique.")

        object.__setattr__(self, "tools", tools)


@dataclass(frozen=True)
class ModelResponse:
    text: str
    model_id: str
    provider: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    tool_calls: tuple[ToolCall, ...] = ()

    def __post_init__(self):
        calls = tuple(self.tool_calls)

        if any(not isinstance(call, ToolCall) for call in calls):
            raise TypeError("Every tool call must be a ToolCall.")

        call_ids = [call.id for call in calls]
        if len(call_ids) != len(set(call_ids)):
            raise ValueError("ToolCall IDs must be unique.")

        object.__setattr__(self, "tool_calls", calls)


class ModelAdapter(Protocol):
    """Synchronous model adapter contract."""

    @property
    def model_id(self) -> str: ...

    @property
    def provider(self) -> str: ...

    def generate(self, request: ModelRequest) -> ModelResponse: ...
