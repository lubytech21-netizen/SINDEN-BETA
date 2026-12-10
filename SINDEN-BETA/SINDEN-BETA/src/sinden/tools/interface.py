from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable


ToolHandler = Callable[[dict[str, Any]], Any]


class FrozenMapping(Mapping):
    """Recursively immutable mapping that supports deepcopy safely."""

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
        raise TypeError("FrozenMapping is immutable.")

    def __deepcopy__(self, memo):
        return self


def _freeze_schema_value(value):
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Schema mapping keys must be strings.")
        return FrozenMapping({
            key: _freeze_schema_value(item)
            for key, item in value.items()
        })

    if isinstance(value, (list, tuple)):
        return tuple(_freeze_schema_value(item) for item in value)

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    raise ValueError(
        f"Unsupported mutable or non-JSON schema value: "
        f"{type(value).__name__}"
    )


def _matches_type(value: Any, expected: str) -> bool:
    checks = {
        "object": lambda v: isinstance(v, Mapping),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "null": lambda v: v is None,
    }
    if expected not in checks:
        raise ValueError(f"Unsupported schema type: {expected}")
    return checks[expected](value)


def _validate_value(value: Any, schema: Mapping, path: str) -> None:
    expected = schema.get("type")
    if expected and not _matches_type(value, expected):
        raise ValueError(f"{path} must be of type {expected}")

    if expected == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])

        if not isinstance(properties, Mapping) or not isinstance(required, (list, tuple)):
            raise ValueError(f"Invalid object schema at {path}")

        missing = [key for key in required if key not in value]
        if missing:
            raise ValueError(f"{path} missing required fields: {missing}")

        allow_extra = schema.get("additionalProperties", False)
        for key, item in value.items():
            if key in properties:
                _validate_value(item, properties[key], f"{path}.{key}")
            elif not allow_extra:
                raise ValueError(f"{path} contains unknown field: {key}")

    if expected == "array" and "items" in schema:
        for index, item in enumerate(value):
            _validate_value(item, schema["items"], f"{path}[{index}]")


@dataclass(frozen=True)
class ToolSpec:
    """Trusted metadata and handler for one registered tool."""

    name: str
    capability: str
    description: str
    handler: ToolHandler = field(repr=False, compare=False)
    input_schema: dict[str, Any] = field(default_factory=dict)

    external: bool = False
    destructive: bool = False
    requires_shell: bool = False
    requires_network: bool = False

    def __post_init__(self):
        for field_name in ("name", "capability", "description"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} is required.")

        if not callable(self.handler):
            raise ValueError("Tool handler must be callable.")

        if not isinstance(self.input_schema, dict):
            raise ValueError("input_schema must be a dictionary.")

        if self.input_schema.get("type") != "object":
            raise ValueError("Tool input schema must have type 'object'.")

        schema_snapshot = deepcopy(self.input_schema)
        frozen_schema = _freeze_schema_value(schema_snapshot)
        object.__setattr__(self, "input_schema", frozen_schema)

        for flag in (
            "external", "destructive", "requires_shell", "requires_network"
        ):
            if not isinstance(getattr(self, flag), bool):
                raise ValueError(f"{flag} must be boolean.")

    def validate_payload(self, payload: dict[str, Any]) -> None:
        if not isinstance(payload, dict):
            raise ValueError("Tool payload must be an object.")
        _validate_value(payload, self.input_schema, "payload")
