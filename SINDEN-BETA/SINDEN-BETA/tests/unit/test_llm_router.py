import pytest

from sinden.llm.capabilities import ModelCapabilities
from sinden.llm.errors import NoCompatibleModel
from sinden.llm.interface import ModelRequest, ModelResponse
from sinden.llm.registry import ModelDescriptor, ModelRegistry
from sinden.llm.router import ModelRouter
from sinden.llm.providers.callable import CallableModelAdapter


def add_model(
    registry,
    model_id,
    provider,
    *,
    local=False,
    priority=100,
    context=4096,
    vision=False,
):
    modalities = ("text", "image") if vision else ("text",)
    capabilities = ModelCapabilities(
        max_context_tokens=context,
        modalities=modalities,
        vision=vision,
    )
    descriptor = ModelDescriptor(
        model_id, provider, capabilities, local=local, priority=priority
    )
    adapter = CallableModelAdapter(
        provider,
        model_id,
        lambda request: ModelResponse("answer", model_id, provider),
    )
    registry.register(descriptor, adapter)


def test_router_selects_preferred_provider():
    registry = ModelRegistry()
    add_model(registry, "remote", "remote")
    add_model(registry, "local", "local", local=True)
    route = ModelRouter(registry).select(
        provider_order=("local", "remote")
    )
    assert route.model_id == "local"


def test_router_supports_local_only():
    registry = ModelRegistry()
    add_model(registry, "remote", "remote")
    add_model(registry, "local", "local", local=True)
    route = ModelRouter(registry).select(local_only=True)
    assert route.local is True


def test_router_filters_context_and_modality():
    registry = ModelRegistry()
    add_model(registry, "small", "local", context=2048)
    add_model(registry, "vision", "local", context=8192, vision=True)
    route = ModelRouter(registry).select(
        required_modalities=("text", "image"),
        min_context_tokens=4096,
    )
    assert route.model_id == "vision"


def test_router_fails_when_no_model_matches():
    registry = ModelRegistry()
    add_model(registry, "small", "local", context=1024)
    with pytest.raises(NoCompatibleModel):
        ModelRouter(registry).select(min_context_tokens=8192)


def test_router_generate_invokes_adapter():
    registry = ModelRegistry()
    add_model(registry, "local-model", "local", local=True)
    request = ModelRequest(
        messages=({"role": "user", "content": "hello"},)
    )
    response = ModelRouter(registry).generate(request, local_only=True)
    assert response.text == "answer"
    assert response.model_id == "local-model"


def test_router_rejects_disabled_model():
    registry = ModelRegistry()
    descriptor = ModelDescriptor(
        "disabled",
        "local",
        ModelCapabilities(max_context_tokens=4096),
        local=True,
        enabled=False,
    )
    adapter = CallableModelAdapter(
        "local", "disabled",
        lambda request: ModelResponse("x", "disabled", "local"),
    )
    registry.register(descriptor, adapter)
    with pytest.raises(NoCompatibleModel):
        ModelRouter(registry).select()


def test_router_honors_explicit_model():
    registry = ModelRegistry()
    add_model(registry, "a", "local")
    add_model(registry, "b", "local")
    route = ModelRouter(registry).select(preferred_model="b")
    assert route.model_id == "b"


def test_router_requires_tool_capability_when_tools_are_supplied():
    from sinden.llm import ToolDefinition

    registry = ModelRegistry()

    add_model(registry, "text-only", "local", local=True)

    registry.register(
        ModelDescriptor(
            "tool-model",
            "local",
            ModelCapabilities(
                max_context_tokens=4096,
                tool_calling=True,
            ),
            local=True,
            priority=200,
        ),
        CallableModelAdapter(
            "local",
            "tool-model",
            lambda request: ModelResponse(
                "",
                "tool-model",
                "local",
            ),
        ),
    )

    request = ModelRequest(
        messages=({"role": "user", "content": "Read notes."},),
        tools=(
            ToolDefinition(
                name="workspace_read",
                description="Read a workspace file.",
                input_schema={"type": "object"},
            ),
        ),
    )

    response = ModelRouter(registry).generate(request)

    assert response.model_id == "tool-model"


def test_router_rejects_tool_request_without_tool_capable_model():
    from sinden.llm import ToolDefinition

    registry = ModelRegistry()
    add_model(registry, "text-only", "local", local=True)

    request = ModelRequest(
        messages=({"role": "user", "content": "Read notes."},),
        tools=(
            ToolDefinition(
                name="workspace_read",
                description="Read a workspace file.",
                input_schema={"type": "object"},
            ),
        ),
    )

    with pytest.raises(NoCompatibleModel):
        ModelRouter(registry).generate(request)


def test_manual_router_requires_provider_and_model():
    with pytest.raises(ValueError, match="selected_provider"):
        ModelRouter(
            ModelRegistry(),
            selection_mode="manual",
            selected_model_id="model-a",
        )

    with pytest.raises(ValueError, match="selected_model_id"):
        ModelRouter(
            ModelRegistry(),
            selection_mode="manual",
            selected_provider="provider-a",
        )


def test_manual_router_selects_only_configured_provider_and_model():
    registry = ModelRegistry()
    add_model(registry, "model-a", "provider-a", priority=200)
    add_model(registry, "model-b", "provider-b", priority=1)

    router = ModelRouter(
        registry,
        selection_mode="manual",
        selected_provider="provider-a",
        selected_model_id="model-a",
    )

    route = router.select(provider_order=("provider-b", "provider-a"))

    assert route.model_id == "model-a"
    assert route.provider == "provider-a"
    assert route.reason == "manual_selection"


def test_manual_router_rejects_caller_model_override():
    from sinden.llm.errors import ModelSelectionError

    registry = ModelRegistry()
    add_model(registry, "model-a", "provider-a")
    add_model(registry, "model-b", "provider-b")

    router = ModelRouter(
        registry,
        selection_mode="manual",
        selected_provider="provider-a",
        selected_model_id="model-a",
    )

    with pytest.raises(ModelSelectionError, match="conflicts"):
        router.select(preferred_model="model-b")


def test_manual_router_does_not_fallback_if_selected_model_is_missing():
    registry = ModelRegistry()
    add_model(registry, "available-model", "provider-b")

    router = ModelRouter(
        registry,
        selection_mode="manual",
        selected_provider="provider-a",
        selected_model_id="missing-model",
    )

    with pytest.raises(NoCompatibleModel):
        router.select()


def test_manual_router_does_not_fallback_if_selected_model_is_disabled():
    registry = ModelRegistry()
    add_model(registry, "fallback-model", "provider-a")

    registry.register(
        ModelDescriptor(
            "selected-model",
            "provider-a",
            ModelCapabilities(max_context_tokens=4096),
            enabled=False,
        ),
        CallableModelAdapter(
            "provider-a",
            "selected-model",
            lambda request: ModelResponse(
                "should not run", "selected-model", "provider-a"
            ),
        ),
    )

    router = ModelRouter(
        registry,
        selection_mode="manual",
        selected_provider="provider-a",
        selected_model_id="selected-model",
    )

    with pytest.raises(NoCompatibleModel):
        router.select()


def test_manual_router_does_not_fallback_for_missing_tool_capability():
    from sinden.llm import ToolDefinition

    registry = ModelRegistry()
    add_model(registry, "fallback-model", "provider-a")

    router = ModelRouter(
        registry,
        selection_mode="manual",
        selected_provider="provider-a",
        selected_model_id="fallback-model",
    )

    request = ModelRequest(
        messages=({"role": "user", "content": "Read a file."},),
        tools=(
            ToolDefinition(
                name="workspace_read",
                description="Read a file.",
                input_schema={"type": "object"},
            ),
        ),
    )

    with pytest.raises(NoCompatibleModel):
        router.generate(request)


def test_legacy_router_keeps_automatic_selection():
    registry = ModelRegistry()
    add_model(registry, "model-a", "provider-a", priority=100)
    add_model(registry, "model-b", "provider-b", priority=1)

    router = ModelRouter(registry)

    assert router.select().model_id == "model-b"


def test_manual_router_rejects_provider_model_mismatch():
    registry = ModelRegistry()
    add_model(registry, "model-a", "provider-a")

    router = ModelRouter(
        registry,
        selection_mode="manual",
        selected_provider="provider-b",
        selected_model_id="model-a",
    )

    with pytest.raises(NoCompatibleModel):
        router.select()
