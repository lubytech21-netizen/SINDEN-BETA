import json

import pytest

from sinden.llm.errors import ModelSelectionError
from sinden.runtime.bootstrap import (
    RuntimeBootstrapError,
    build_model_runtime,
)


def write_config(tmp_path, *, provider="openai", model_id="gpt-4.1"):
    path = tmp_path / "model_selection.json"
    path.write_text(
        json.dumps({
            "selection_mode": "manual",
            "provider": provider,
            "model_id": model_id,
        }),
        encoding="utf-8",
    )
    return path


def test_builds_agent_with_manually_selected_openai_runtime(
    tmp_path,
):
    path = write_config(tmp_path)

    runtime = build_model_runtime(
        path,
        environ={"OPENAI_API_KEY": "test-key"},
    )

    try:
        assert runtime.config.provider == "openai"
        assert runtime.config.model_id == "gpt-4.1"
        assert runtime.agent.router is runtime.router
        assert runtime.router.selection_mode == "manual"

        descriptor, adapter = runtime.registry.get("gpt-4.1")
        assert descriptor.provider == "openai"
        assert descriptor.enabled is True
        assert adapter is runtime.adapter

        route = runtime.router.select()
        assert route.provider == "openai"
        assert route.model_id == "gpt-4.1"
        assert route.reason == "manual_selection"
    finally:
        runtime.close()


def test_missing_api_key_fails_closed(tmp_path):
    path = write_config(tmp_path)

    with pytest.raises(RuntimeBootstrapError, match="OPENAI_API_KEY"):
        build_model_runtime(path, environ={})


def test_unimplemented_provider_is_rejected(tmp_path):
    path = write_config(tmp_path, provider="anthropic")

    with pytest.raises(RuntimeBootstrapError, match="not implemented"):
        build_model_runtime(path, environ={"OPENAI_API_KEY": "test-key"})


def test_unregistered_model_is_rejected(tmp_path):
    path = write_config(tmp_path, model_id="gpt-model-unknown")

    with pytest.raises(RuntimeBootstrapError, match="not registered"):
        build_model_runtime(path, environ={"OPENAI_API_KEY": "test-key"})


def test_missing_config_fails_with_safe_error(tmp_path):
    path = tmp_path / "missing.json"

    with pytest.raises(RuntimeBootstrapError, match="could not be loaded"):
        build_model_runtime(path, environ={"OPENAI_API_KEY": "test-key"})


def test_runtime_router_does_not_select_an_alternative_model(tmp_path):
    path = write_config(tmp_path)
    runtime = build_model_runtime(
        path,
        environ={"OPENAI_API_KEY": "test-key"},
    )

    try:
        with pytest.raises(ModelSelectionError, match="conflicts"):
            runtime.router.select(
                preferred_model="some-other-model",
            )
    finally:
        runtime.close()
