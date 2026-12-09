import json

import pytest

from sinden.llm import (
    ModelCapabilities,
    ModelDescriptor,
    ModelRegistry,
    ModelResponse,
    ModelSelectionConfig,
)
from sinden.llm.providers.callable import CallableModelAdapter


def make_registry():
    registry = ModelRegistry()

    registry.register(
        ModelDescriptor(
            model_id="gpt-4.1",
            provider="openai",
            capabilities=ModelCapabilities(
                max_context_tokens=128000,
                tool_calling=True,
            ),
        ),
        CallableModelAdapter(
            "openai",
            "gpt-4.1",
            lambda request: ModelResponse(
                "test response",
                "gpt-4.1",
                "openai",
            ),
        ),
    )

    registry.register(
        ModelDescriptor(
            model_id="claude-test",
            provider="anthropic",
            capabilities=ModelCapabilities(max_context_tokens=200000),
        ),
        CallableModelAdapter(
            "anthropic",
            "claude-test",
            lambda request: ModelResponse(
                "fallback must not run",
                "claude-test",
                "anthropic",
            ),
        ),
    )

    return registry


def test_load_manual_model_selection_config(tmp_path):
    path = tmp_path / "model_selection.json"
    path.write_text(
        json.dumps({
            "selection_mode": "manual",
            "provider": "openai",
            "model_id": "gpt-4.1",
        }),
        encoding="utf-8",
    )

    config = ModelSelectionConfig.from_file(path)

    assert config.selection_mode == "manual"
    assert config.provider == "openai"
    assert config.model_id == "gpt-4.1"


def test_config_creates_router_pinned_to_selected_model():
    config = ModelSelectionConfig(
        selection_mode="manual",
        provider="openai",
        model_id="gpt-4.1",
    )

    router = config.create_router(make_registry())
    route = router.select()

    assert route.provider == "openai"
    assert route.model_id == "gpt-4.1"
    assert route.reason == "manual_selection"


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "selection_mode": "auto",
            "provider": "openai",
            "model_id": "gpt-4.1",
        },
        {
            "selection_mode": "manual",
            "provider": "",
            "model_id": "gpt-4.1",
        },
        {
            "selection_mode": "manual",
            "provider": "openai",
            "model_id": " ",
        },
    ],
)
def test_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        ModelSelectionConfig(**kwargs)


def test_config_rejects_unknown_json_fields(tmp_path):
    path = tmp_path / "model_selection.json"
    path.write_text(
        json.dumps({
            "selection_mode": "manual",
            "provider": "openai",
            "model_id": "gpt-4.1",
            "api_key": "must-not-be-here",
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unknown"):
        ModelSelectionConfig.from_file(path)


def test_config_rejects_missing_json_fields(tmp_path):
    path = tmp_path / "model_selection.json"
    path.write_text(
        json.dumps({
            "selection_mode": "manual",
            "provider": "openai",
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing"):
        ModelSelectionConfig.from_file(path)
