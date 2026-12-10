"""Composition root for explicitly selected model runtimes."""

from dataclasses import dataclass
import os
from pathlib import Path
from collections.abc import Mapping
from typing import Any

from sinden.agent import SindenAgent
from sinden.llm.capabilities import ModelCapabilities
from sinden.llm.config import ModelSelectionConfig
from sinden.llm.providers.groq import GroqAdapter
from sinden.llm.providers.mistral import MistralAdapter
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
    adapter: Any

    @property
    def router(self):
        return self.agent.router

    def close(self) -> None:
        self.adapter.close()


_OPENAI_MODEL = "gpt-4.1"
_OPENAI_CONTEXT = 1_047_576

_MISTRAL_MODELS = {
    "mistral-small-latest": 32_000,
    "mistral-large-latest": 128_000,
    "open-mistral-nemo": 128_000,
    "open-mixtral-8x7b": 32_000,
    "open-mixtral-8x22b": 64_000,
    "codestral-latest": 256_000,
}

# Groq free-tier compatible models. Context sizes are approximate.
_GROQ_MODELS = {
    "openai/gpt-oss-120b": 131_072,
    "openai/gpt-oss-20b": 131_072,
    "qwen/qwen3.8-27b": 32_768,
    "meta-llama/llama-4-scout-17b-16e-instruct": 131_072,
}


def build_model_runtime(
    config_path: str | Path,
    *,
    environ: Mapping[str, str] | None = None,
) -> ModelRuntime:
    """Build the manually selected model runtime.

    Supported providers:
      - ``openai``  : GPT-4.1 via Responses API
      - ``mistral`` : Mistral Chat Completions
      - ``groq``    : Groq Chat Completions (free tier friendly)
    """
    environment = os.environ if environ is None else environ

    try:
        config = ModelSelectionConfig.from_file(config_path)
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeBootstrapError(
            "Model selection configuration could not be loaded."
        ) from exc

    if config.provider not in ("openai", "mistral", "groq"):
        raise RuntimeBootstrapError(
            f"Provider is not implemented: {config.provider}"
        )

    registry = ModelRegistry()
    adapter = None

    try:
        if config.provider == "openai":
            if config.model_id != _OPENAI_MODEL:
                raise RuntimeBootstrapError(
                    "OpenAI model is not registered by this runtime: "
                    f"{config.model_id}"
                )
            api_key = environment.get("OPENAI_API_KEY", "").strip()
            if not api_key:
                raise RuntimeBootstrapError(
                    "OPENAI_API_KEY is required to initialize the "
                    "OpenAI runtime."
                )
            adapter = OpenAIResponsesAdapter(
                model_id=config.model_id,
                api_key=api_key,
                api_key_env="OPENAI_API_KEY",
            )
            capabilities = ModelCapabilities(
                max_context_tokens=_OPENAI_CONTEXT,
                modalities=("text",),
                tool_calling=False,
            )

        elif config.provider == "mistral":
            if config.model_id not in _MISTRAL_MODELS:
                raise RuntimeBootstrapError(
                    "Mistral model is not registered by this runtime: "
                    f"{config.model_id}. Known models: "
                    f"{sorted(_MISTRAL_MODELS)}"
                )
            api_key = environment.get("MISTRAL_API_KEY", "").strip()
            if not api_key:
                raise RuntimeBootstrapError(
                    "MISTRAL_API_KEY is required to initialize the "
                    "Mistral runtime."
                )
            adapter = MistralAdapter(
                model_id=config.model_id,
                api_key=api_key,
                api_key_env="MISTRAL_API_KEY",
            )
            capabilities = ModelCapabilities(
                max_context_tokens=_MISTRAL_MODELS[config.model_id],
                modalities=("text",),
                tool_calling=False,
            )

        else:  # groq
            if config.model_id not in _GROQ_MODELS:
                raise RuntimeBootstrapError(
                    "Groq model is not registered by this runtime: "
                    f"{config.model_id}. Known models: "
                    f"{sorted(_GROQ_MODELS)}"
                )
            api_key = environment.get("GROQ_API_KEY", "").strip()
            if not api_key:
                raise RuntimeBootstrapError(
                    "GROQ_API_KEY is required to initialize the "
                    "Groq runtime."
                )
            adapter = GroqAdapter(
                model_id=config.model_id,
                api_key=api_key,
                api_key_env="GROQ_API_KEY",
            )
            capabilities = ModelCapabilities(
                max_context_tokens=_GROQ_MODELS[config.model_id],
                modalities=("text",),
                tool_calling=False,
            )

        registry.register(
            ModelDescriptor(
                model_id=config.model_id,
                provider=config.provider,
                capabilities=capabilities,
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
    except RuntimeBootstrapError:
        if adapter is not None:
            adapter.close()
        raise
    except Exception as exc:
        if adapter is not None:
            adapter.close()
        raise RuntimeBootstrapError(
            "Selected model runtime could not be constructed."
        ) from exc
