import pytest

from sinden.llm.capabilities import ModelCapabilities
from sinden.llm.interface import ModelResponse
from sinden.llm.registry import ModelDescriptor, ModelRegistry
from sinden.llm.providers.callable import CallableModelAdapter


def make_model(model_id="model-a", provider="test"):
    adapter = CallableModelAdapter(
        provider,
        model_id,
        lambda request: ModelResponse("ok", model_id, provider),
    )
    descriptor = ModelDescriptor(
        model_id,
        provider,
        ModelCapabilities(max_context_tokens=4096),
    )
    return descriptor, adapter


def test_registry_registers_and_retrieves():
    registry = ModelRegistry()
    descriptor, adapter = make_model()
    registry.register(descriptor, adapter)
    assert registry.get("model-a")[0] == descriptor


def test_registry_rejects_duplicate_model():
    registry = ModelRegistry()
    descriptor, adapter = make_model()
    registry.register(descriptor, adapter)
    with pytest.raises(ValueError):
        registry.register(descriptor, adapter)


def test_registry_unregisters_model():
    registry = ModelRegistry()
    descriptor, adapter = make_model()
    registry.register(descriptor, adapter)
    assert registry.unregister("model-a") is True
    assert registry.unregister("model-a") is False


def test_registry_rejects_adapter_identity_mismatch():
    registry = ModelRegistry()
    descriptor, _ = make_model()
    _, adapter = make_model(model_id="other")
    with pytest.raises(ValueError):
        registry.register(descriptor, adapter)
