import pytest

from sinden.llm import (
    ModelRequest,
    ModelResponse,
    ToolCall,
    ToolDefinition,
)


def sample_definition():
    return ToolDefinition(
        name="workspace_read",
        description="Read a file from the authorized workspace.",
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    )


def test_tool_definition_is_public_and_serializable():
    tool = sample_definition()

    data = tool.to_dict()

    assert data["name"] == "workspace_read"
    assert data["input_schema"]["type"] == "object"
    assert "handler" not in data


def test_tool_definition_schema_is_immutable():
    tool = sample_definition()

    with pytest.raises(TypeError):
        tool.input_schema["name"] = "changed"

    with pytest.raises(TypeError):
        tool.input_schema["properties"]["path"]["type"] = "integer"


def test_tool_call_snapshots_arguments():
    arguments = {
        "path": "notes.txt",
        "options": {"encoding": "utf-8"},
    }

    call = ToolCall(
        id="call-1",
        name="workspace_read",
        arguments=arguments,
    )

    arguments["path"] = "tampered.txt"

    assert call.arguments["path"] == "notes.txt"

    with pytest.raises(TypeError):
        call.arguments["path"] = "changed"


def test_tool_call_serializes_to_plain_json_data():
    call = ToolCall(
        id="call-1",
        name="workspace_read",
        arguments={"path": "notes.txt"},
    )

    assert call.to_dict() == {
        "id": "call-1",
        "name": "workspace_read",
        "arguments": {"path": "notes.txt"},
    }


def test_tool_call_rejects_non_object_arguments():
    with pytest.raises(ValueError):
        ToolCall("call-1", "workspace_read", ["notes.txt"])


def test_tool_call_rejects_non_json_values():
    with pytest.raises(ValueError):
        ToolCall(
            "call-1",
            "workspace_read",
            {"path": object()},
        )


def test_model_request_accepts_tool_definitions():
    request = ModelRequest(
        messages=({"role": "user", "content": "Read notes."},),
        tools=(sample_definition(),),
    )

    assert len(request.tools) == 1
    assert request.tools[0].name == "workspace_read"


def test_model_request_rejects_duplicate_tool_names():
    tool = sample_definition()

    with pytest.raises(ValueError, match="unique"):
        ModelRequest(
            messages=({"role": "user", "content": "Read notes."},),
            tools=(tool, tool),
        )


def test_model_response_accepts_tool_calls():
    response = ModelResponse(
        text="",
        model_id="test-model",
        provider="test",
        tool_calls=(
            ToolCall(
                "call-1",
                "workspace_read",
                {"path": "notes.txt"},
            ),
        ),
    )

    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].name == "workspace_read"


def test_model_response_rejects_duplicate_call_ids():
    call = ToolCall(
        "call-1",
        "workspace_read",
        {"path": "notes.txt"},
    )

    with pytest.raises(ValueError, match="unique"):
        ModelResponse(
            text="",
            model_id="test-model",
            provider="test",
            tool_calls=(call, call),
        )


def test_old_model_response_constructor_remains_compatible():
    response = ModelResponse("answer", "model", "provider")

    assert response.text == "answer"
    assert response.tool_calls == ()


def test_old_model_request_constructor_remains_compatible():
    request = ModelRequest(
        messages=({"role": "user", "content": "hello"},)
    )

    assert request.tools == ()
