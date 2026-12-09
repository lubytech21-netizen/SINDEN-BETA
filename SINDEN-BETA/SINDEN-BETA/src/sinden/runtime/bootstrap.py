"""Composition root for explicitly selected model runtimes."""

from dataclasses import dataclass
import os
from pathlib import Path
from collections.abc import Mapping

from sinden.agent import SindenAgent
from sinden.llm.capabilities import ModelCapabilities
from sinden.llm.config import ModelSelectionConfig
from sinden.llm.providers.openai import OpenAIResponsesAdapter
from sinden.llm.registry import ModelDescriptor, ModelRegistry


class RuntimeBootstrapError(RuntimeError):
    """Raised when the configured model runtime cannot be constructed."""


@dataclass
class ModelRuntime:
    """Owned model runtime and resources created by the composition root."""

    config: ModelSelectionConfig
    registry: ModelRegistry
    agent: SindenAgent
    adapter: OpenAIResponsesAdapter

    @property
    def router(self):
        return self.agent.router

    def close(self) -> None:
        """Release resources owned by this runtime."""
        self.adapter.close()


def build_model_runtime(
    config_path: str | Path,
    *,
    environ: Mapping[str, str] | None = None,
) -> ModelRuntime:
    """Build the manually selected model runtime.

    This first implementation deliberately supports only OpenAI GPT-4.1.
    Other providers must have their own implemented adapters and capability
    declarations before they can be enabled here.
    """
    environment = os.environ if environ is None else environ

    try:
        config = ModelSelectionConfig.from_file(config_path)
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeBootstrapError(
            "Model selection configuration could not be loaded."
        ) from exc

    if config.provider != "openai":
        raise RuntimeBootstrapError(
            f"Provider is not implemented: {config.provider}"
        )

    if config.model_id != "gpt-4.1":
        raise RuntimeBootstrapError(
            f"OpenAI model is not registered by this runtime: {config.model_id}"
        )

    api_key = environment.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeBootstrapError(
            "OPENAI_API_KEY is required to initialize the OpenAI runtime."
        )

    registry = ModelRegistry()
    adapter = None

    try:
        adapter = OpenAIResponsesAdapter(
            model_id=config.model_id,
            api_key=api_key,
            api_key_env="OPENAI_API_KEY",
        )

        registry.register(
            ModelDescriptor(
                model_id=config.model_id,
                provider=config.provider,
                capabilities=ModelCapabilities(
                    max_context_tokens=1_047_576,
                    modalities=("text",),
                    tool_calling=False,
                ),
                local=False,
                priority=100,
                enabled=True,
            ),
            adapter,
        )

        router = config.create_router(registry)
        agent = SindenAgent(router=router)

        return ModelRuntime(
            config=config,
            registry=registry,
            agent=agent,
            adapter=adapter,
        )
    except Exception as exc:
        if adapter is not None:
            adapter.close()
        raise RuntimeBootstrapError(
            "Selected model runtime could not be constructed."
        ) from exc
