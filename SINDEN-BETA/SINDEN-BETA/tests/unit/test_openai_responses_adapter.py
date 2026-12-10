import json

import httpx
import pytest

from sinden.llm import ModelRequest, ToolDefinition
from sinden.llm.errors import ModelUnavailable
from sinden.llm.providers import OpenAIResponsesAdapter


def make_adapter(handler, *, model_id="gpt-test"):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAIResponsesAdapter(
        model_id,
        client=client,
    )


def test_openai_adapter_parses_text_and_usage(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")

    def handler(request):
        assert request.url.path == "/v1/responses"
        assert request.headers["Authorization"] == "Bearer test-secret"

        payload = json.loads(request.content)
        assert payload["model"] == "gpt-test"
        assert payload["max_output_tokens"] == 128
        assert payload["store"] is False

        return httpx.Response(
            200,
            json={
                "id": "resp-test",
                "status": "completed",
                "model": "gpt-test",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": "Hello from OpenAI"}
                        ],
                    }
                ],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                },
            },
        )

    adapter = make_adapter(handler)
    response = adapter.generate(
        ModelRequest(
            messages=({"role": "user", "content": "Hello"},),
            max_tokens=128,
        )
    )

    assert response.text == "Hello from OpenAI"
    assert response.model_id == "gpt-test"
    assert response.provider == "openai"
    assert response.input_tokens == 10
    assert response.output_tokens == 5
    assert response.metadata["response_id"] == "resp-test"


def test_openai_adapter_maps_function_tools(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")

    def handler(request):
        payload = json.loads(request.content)
        assert payload["tools"][0]["type"] == "function"
        assert payload["tools"][0]["name"] == "workspace_read"
        assert payload["tools"][0]["parameters"]["type"] == "object"
        assert payload["tool_choice"] == "auto"

        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call-123",
                        "name": "workspace_read",
                        "arguments": '{"path":"README.md"}',
                    }
                ],
                "usage": {},
            },
        )

    adapter = make_adapter(handler)
    response = adapter.generate(
        ModelRequest(
            messages=({"role": "user", "content": "Read README"},),
            max_tokens=128,
            tools=(
                ToolDefinition(
                    name="workspace_read",
                    description="Read a workspace file.",
                    input_schema={
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                ),
            ),
        )
    )

    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].id == "call-123"
    assert response.tool_calls[0].name == "workspace_read"
    assert response.tool_calls[0].to_dict()["arguments"] == {
        "path": "README.md"
    }


def test_openai_adapter_maps_assistant_calls_and_tool_outputs(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")

    def handler(request):
        payload = json.loads(request.content)
        items = payload["input"]

        function_call = next(
            item for item in items if item["type"] == "function_call"
        )
        function_output = next(
            item for item in items if item["type"] == "function_call_output"
        )

        assert function_call["call_id"] == "call-123"
        assert function_call["name"] == "workspace_read"
        assert json.loads(function_call["arguments"]) == {"path": "README.md"}

        assert function_output["call_id"] == "call-123"
        output = json.loads(function_output["output"])
        assert output["status"] == "success"

        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": "File read."}
                        ],
                    }
                ],
                "usage": {},
            },
        )

    adapter = make_adapter(handler)
    response = adapter.generate(
        ModelRequest(
            messages=(
                {"role": "user", "content": "Read README"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-123",
                            "name": "workspace_read",
                            "arguments": {"path": "README.md"},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-123",
                    "name": "workspace_read",
                    "content": {"status": "success", "output": "contents"},
                },
            ),
            max_tokens=128,
        )
    )

    assert response.text == "File read."


def test_openai_adapter_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    adapter = make_adapter(
        lambda request: httpx.Response(200, json={})
    )

    with pytest.raises(ModelUnavailable, match="OPENAI_API_KEY"):
        adapter.generate(
            ModelRequest(
                messages=({"role": "user", "content": "Hello"},),
                max_tokens=128,
            )
        )


def test_openai_adapter_does_not_leak_http_error_body(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")

    adapter = make_adapter(
        lambda request: httpx.Response(
            401,
            text="sensitive provider error body",
        )
    )

    with pytest.raises(ModelUnavailable) as exc:
        adapter.generate(
            ModelRequest(
                messages=({"role": "user", "content": "Hello"},),
                max_tokens=128,
            )
        )

    assert "401" in str(exc.value)
    assert "sensitive provider error body" not in str(exc.value)
    assert "test-secret" not in str(exc.value)


def test_openai_adapter_rejects_incomplete_response(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")

    adapter = make_adapter(
        lambda request: httpx.Response(
            200,
            json={
                "status": "incomplete",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call-incomplete",
                        "name": "workspace_read",
                        "arguments": '{"path":"README.md"}',
                    }
                ],
            },
        )
    )

    with pytest.raises(ModelUnavailable, match="did not complete"):
        adapter.generate(
            ModelRequest(
                messages=({"role": "user", "content": "Hello"},),
                max_tokens=128,
            )
        )


def test_openai_adapter_rejects_output_limit_below_provider_minimum(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")

    adapter = make_adapter(
        lambda request: httpx.Response(200, json={})
    )

    with pytest.raises(ValueError, match="at least 16"):
        adapter.generate(
            ModelRequest(
                messages=({"role": "user", "content": "Hello"},),
                max_tokens=8,
            )
        )


def test_openai_adapter_rejects_malformed_function_arguments(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")

    adapter = make_adapter(
        lambda request: httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call-invalid",
                        "name": "workspace_read",
                        "arguments": "not-json",
                    }
                ],
            },
        )
    )

    with pytest.raises(ModelUnavailable, match="malformed output"):
        adapter.generate(
            ModelRequest(
                messages=({"role": "user", "content": "Hello"},),
                max_tokens=128,
            )
        )


def test_openai_adapter_rejects_invalid_tool_message(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")

    adapter = make_adapter(
        lambda request: httpx.Response(200, json={})
    )

    with pytest.raises(ValueError, match="tool_call_id"):
        adapter.generate(
            ModelRequest(
                messages=(
                    {"role": "tool", "content": "missing call ID"},
                ),
                max_tokens=128,
            )
        )
