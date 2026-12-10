import pytest

from sinden.security import SecurityPolicy
from sinden.tools import ToolRegistry, ToolSpec


def make_spec(name="workspace_read", **kwargs):
    defaults = dict(
        name=name,
        capability="read",
        description="Read authorized workspace data",
        handler=lambda payload: {"ok": True},
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    )
    defaults.update(kwargs)
    return ToolSpec(**defaults)


def test_register_and_retrieve_tool():
    registry = ToolRegistry(SecurityPolicy())
    registry.register(make_spec())

    spec = registry.get("workspace_read")
    assert spec.name == "workspace_read"
    assert spec.capability == "read"
    assert len(registry) == 1


def test_unknown_tool_is_rejected():
    registry = ToolRegistry(SecurityPolicy())

    with pytest.raises(KeyError):
        registry.get("unknown")


def test_unlisted_tool_cannot_be_registered():
    registry = ToolRegistry(SecurityPolicy())

    with pytest.raises(PermissionError):
        registry.register(make_spec(name="unknown_tool"))


def test_duplicate_registration_is_rejected():
    registry = ToolRegistry(SecurityPolicy())
    registry.register(make_spec())

    with pytest.raises(ValueError, match="already registered"):
        registry.register(make_spec())


def test_payload_schema_accepts_valid_payload():
    spec = make_spec()
    spec.validate_payload({"path": "notes.txt"})


def test_payload_schema_rejects_missing_required_field():
    spec = make_spec()

    with pytest.raises(ValueError, match="missing required"):
        spec.validate_payload({})


def test_payload_schema_rejects_unknown_field():
    spec = make_spec()

    with pytest.raises(ValueError, match="unknown field"):
        spec.validate_payload({
            "path": "notes.txt",
            "unexpected": True,
        })


def test_payload_schema_rejects_wrong_type():
    spec = make_spec()

    with pytest.raises(ValueError, match="type string"):
        spec.validate_payload({"path": 123})


def test_shell_tool_rejected_by_policy():
    registry = ToolRegistry(SecurityPolicy())

    with pytest.raises(PermissionError, match="Shell"):
        registry.register(
            make_spec(
                name="workspace_execute",
                requires_shell=True,
            )
        )


def test_registry_unregister():
    registry = ToolRegistry(SecurityPolicy())
    registry.register(make_spec())

    assert registry.unregister("workspace_read")
    assert not registry.unregister("workspace_read")
    assert len(registry) == 0


def test_registry_schema_is_deeply_immutable():
    registry = ToolRegistry(SecurityPolicy())
    registry.register(make_spec())

    retrieved = registry.get("workspace_read")

    with pytest.raises(TypeError):
        retrieved.input_schema["properties"]["path"]["type"] = "integer"

    with pytest.raises(TypeError):
        retrieved.input_schema["properties"]["new"] = {"type": "string"}

    stored = registry.get("workspace_read")
    assert stored.input_schema["properties"]["path"]["type"] == "string"


def test_tool_spec_schema_isolated_from_source_mutation():
    schema = {
        "type": "object",
        "properties": {
            "tags": {
                "type": "array",
                "items": {"type": "string"},
            }
        },
        "required": ["tags"],
    }

    spec = make_spec(input_schema=schema)

    schema["properties"]["tags"]["items"]["type"] = "integer"
    schema["required"].append("other")

    assert spec.input_schema["properties"]["tags"]["items"]["type"] == "string"
    assert spec.input_schema["required"] == ("tags",)


def test_tool_spec_schema_arrays_are_immutable():
    spec = make_spec()

    assert isinstance(spec.input_schema["required"], tuple)

    with pytest.raises(AttributeError):
        spec.input_schema["required"].append("other")


def test_registry_deepcopy_works_with_frozen_schema():
    from copy import deepcopy

    registry = ToolRegistry(SecurityPolicy())
    registry.register(make_spec())

    retrieved = registry.get("workspace_read")
    copied = deepcopy(retrieved)

    assert copied.name == retrieved.name
    assert copied.input_schema["properties"]["path"]["type"] == "string"

    with pytest.raises(TypeError):
        copied.input_schema["properties"]["path"]["type"] = "integer"


def test_array_schema_validates_list_payload():
    spec = make_spec(
        input_schema={
            "type": "object",
            "properties": {
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                }
            },
            "required": ["tags"],
            "additionalProperties": False,
        }
    )

    spec.validate_payload({"tags": ["alpha", "beta"]})

    with pytest.raises(ValueError, match="type string"):
        spec.validate_payload({"tags": ["alpha", 123]})


def test_external_metadata_is_owned_by_tool_spec():
    spec = make_spec(external=True, destructive=True)

    assert spec.external is True
    assert spec.destructive is True
    assert spec.requires_shell is False


def test_array_schema_rejects_tuple_payload():
    spec = make_spec(
        input_schema={
            "type": "object",
            "properties": {
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                }
            },
            "required": ["tags"],
        }
    )

    with pytest.raises(ValueError, match="type array"):
        spec.validate_payload({"tags": ("alpha", "beta")})


def test_registry_starts_open():
    registry = ToolRegistry(SecurityPolicy())

    assert registry.is_sealed is False


def test_registry_seal_is_idempotent():
    registry = ToolRegistry(SecurityPolicy())

    registry.seal()
    registry.seal()

    assert registry.is_sealed is True


def test_sealed_registry_rejects_registration():
    registry = ToolRegistry(SecurityPolicy())
    registry.seal()

    with pytest.raises(RuntimeError, match="sealed"):
        registry.register(make_spec())


def test_sealed_registry_rejects_unregister():
    registry = ToolRegistry(SecurityPolicy())
    registry.register(make_spec())
    registry.seal()

    with pytest.raises(RuntimeError, match="sealed"):
        registry.unregister("workspace_read")


def test_sealed_registry_allows_read_operations():
    registry = ToolRegistry(SecurityPolicy())
    registry.register(make_spec())
    registry.seal()

    assert registry.get("workspace_read").name == "workspace_read"
    assert len(registry.list_tools()) == 1
    assert len(registry) == 1


def test_open_registry_preserves_unregister_behavior():
    registry = ToolRegistry(SecurityPolicy())
    registry.register(make_spec())

    assert registry.unregister("workspace_read") is True
    assert registry.unregister("workspace_read") is False


def test_register_many_is_atomic_on_duplicate():
    registry = ToolRegistry(
        SecurityPolicy(allowed_tools=("existing", "new_tool"))
    )
    registry.register(make_spec(name="existing"))

    with pytest.raises(ValueError, match="already registered"):
        registry.register_many((
            make_spec(name="new_tool"),
            make_spec(name="existing"),
        ))

    assert len(registry) == 1
    assert registry.get("existing").name == "existing"

    with pytest.raises(KeyError):
        registry.get("new_tool")


def test_register_many_rejects_duplicate_names_in_batch():
    registry = ToolRegistry(SecurityPolicy(allowed_tools=("first",)))

    with pytest.raises(ValueError, match="Duplicate tool in batch"):
        registry.register_many((
            make_spec(name="first"),
            make_spec(name="first"),
        ))

    assert len(registry) == 0


def test_register_many_rejects_sealed_registry_without_mutation():
    registry = ToolRegistry(
        SecurityPolicy(allowed_tools=("first", "second"))
    )
    registry.seal()

    with pytest.raises(RuntimeError, match="sealed"):
        registry.register_many((
            make_spec(name="first"),
            make_spec(name="second"),
        ))

    assert len(registry) == 0


def test_register_many_registers_all_tools():
    registry = ToolRegistry(
        SecurityPolicy(allowed_tools=("first", "second"))
    )

    registry.register_many((
        make_spec(name="first"),
        make_spec(name="second"),
    ))

    assert len(registry) == 2
    assert {spec.name for spec in registry.list_tools()} == {
        "first",
        "second",
    }
