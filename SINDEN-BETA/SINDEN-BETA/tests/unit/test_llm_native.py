import pytest

from sinden.llm.errors import ModelUnavailable
from sinden.llm.interface import ModelRequest, ModelResponse
from sinden.llm.providers.native import NativeModelAdapter


def test_native_adapter_is_not_ready_without_backend():
    adapter = NativeModelAdapter()
    assert adapter.ready is False
    request = ModelRequest(messages=({"role": "user", "content": "hi"},))
    with pytest.raises(ModelUnavailable):
        adapter.generate(request)


def test_native_adapter_delegates_to_backend():
    def backend(request):
        return ModelResponse(
            "native response",
            "sinden-native",
            "sinden-native",
        )

    adapter = NativeModelAdapter(backend=backend)
    request = ModelRequest(messages=({"role": "user", "content": "hi"},))
    assert adapter.ready is True
    assert adapter.generate(request).text == "native response"
