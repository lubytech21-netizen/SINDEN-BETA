from dataclasses import FrozenInstanceError

import pytest

from sinden.agent.orchestration.identity import ExecutionIdentity
from sinden.llm.interface import ToolCall
from sinden.security.approval import payload_digest


def make_call(arguments=None):
    return ToolCall(
        id="call-1",
        name="workspace_read",
        arguments=arguments if arguments is not None else {"path": "README.md"},
    )


def make_identity(call=None, **overrides):
    values = {
        "trace_id": "trace-1",
        "iteration": 0,
        "call_index": 0,
        "call": call or make_call(),
    }
    values.update(overrides)
    return ExecutionIdentity.from_tool_call(**values)


def test_identity_uses_existing_payload_digest():
    call = make_call({"path": "README.md", "limit": 10})

    identity = make_identity(call)

    assert identity.args_hash == payload_digest(
        {"path": "README.md", "limit": 10}
    )


def test_same_payload_with_different_key_order_has_same_hash():
    first = make_identity(
        make_call({"path": "README.md", "limit": 10})
    )
    second = make_identity(
        make_call({"limit": 10, "path": "README.md"})
    )

    assert first.args_hash == second.args_hash


def test_different_payload_has_different_hash():
    first = make_identity(make_call({"path": "README.md"}))
    second = make_identity(make_call({"path": "LICENSE"}))

    assert first.args_hash != second.args_hash


def test_identity_binds_execution_position_and_call_metadata():
    identity = make_identity()

    assert identity.trace_id == "trace-1"
    assert identity.iteration == 0
    assert identity.call_index == 0
    assert identity.call_id == "call-1"
    assert identity.tool_name == "workspace_read"


def test_identity_is_immutable():
    identity = make_identity()

    with pytest.raises(FrozenInstanceError):
        identity.call_index = 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("trace_id", ""),
        ("call_id", " "),
        ("tool_name", ""),
        ("args_hash", "not-a-hash"),
    ],
)
def test_identity_rejects_invalid_string_fields(field, value):
    values = {
        "trace_id": "trace-1",
        "iteration": 0,
        "call_index": 0,
        "call_id": "call-1",
        "tool_name": "workspace_read",
        "args_hash": "a" * 64,
    }
    values[field] = value

    with pytest.raises(ValueError):
        ExecutionIdentity(**values)


@pytest.mark.parametrize("field", ["iteration", "call_index"])
@pytest.mark.parametrize("value", [-1, True, 1.5, "1"])
def test_identity_rejects_invalid_position_values(field, value):
    values = {
        "trace_id": "trace-1",
        "iteration": 0,
        "call_index": 0,
        "call_id": "call-1",
        "tool_name": "workspace_read",
        "args_hash": "a" * 64,
    }
    values[field] = value

    with pytest.raises((TypeError, ValueError)):
        ExecutionIdentity(**values)


def test_factory_requires_tool_call():
    with pytest.raises(TypeError, match="ToolCall"):
        ExecutionIdentity.from_tool_call(
            trace_id="trace-1",
            iteration=0,
            call_index=0,
            call={"id": "call-1"},
        )


def test_identity_is_deterministic_for_same_execution_input():
    call = make_call({"path": "README.md"})

    first = make_identity(call)
    second = make_identity(call)

    assert first == second
