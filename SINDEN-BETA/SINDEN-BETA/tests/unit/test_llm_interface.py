import pytest

from sinden.llm.interface import ModelRequest, ModelResponse


def test_model_request_validates_input():
    request = ModelRequest(messages=({"role": "user", "content": "hello"},))
    assert request.max_tokens == 1024


def test_model_request_rejects_empty_messages():
    with pytest.raises(ValueError):
        ModelRequest(messages=())


def test_model_request_rejects_invalid_temperature():
    with pytest.raises(ValueError):
        ModelRequest(
            messages=({"role": "user", "content": "hi"},),
            temperature=3,
        )


def test_model_response_is_provider_neutral():
    response = ModelResponse(
        text="hello",
        model_id="test-model",
        provider="test",
    )
    assert response.text == "hello"
