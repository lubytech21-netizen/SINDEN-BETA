"""Deterministic model selection and invocation."""

from dataclasses import dataclass

from .errors import NoCompatibleModel
from .interface import ModelRequest, ModelResponse
from .registry import ModelDescriptor, ModelRegistry


@dataclass(frozen=True)
class ModelRoute:
    model_id: str
    provider: str
    local: bool
    reason: str


class ModelRouter:
    def __init__(
        self,
        registry: ModelRegistry,
        *,
        selection_mode: str = "auto",
        selected_provider: str | None = None,
        selected_model_id: str | None = None,
    ) -> None:
        if selection_mode not in ("auto", "manual"):
            raise ValueError("selection_mode must be 'auto' or 'manual'.")

        if selection_mode == "manual":
            if (
                not isinstance(selected_provider, str)
                or not selected_provider.strip()
            ):
                raise ValueError(
                    "Manual selection requires a non-empty selected_provider."
                )
            if (
                not isinstance(selected_model_id, str)
                or not selected_model_id.strip()
            ):
                raise ValueError(
                    "Manual selection requires a non-empty selected_model_id."
                )
        elif selected_provider is not None or selected_model_id is not None:
            raise ValueError(
                "selected_provider and selected_model_id require manual mode."
            )

        self.registry = registry
        self.selection_mode = selection_mode
        self.selected_provider = (
            selected_provider.strip() if selected_provider is not None else None
        )
        self.selected_model_id = (
            selected_model_id.strip() if selected_model_id is not None else None
        )

    def select(
        self,
        *,
        required_modalities: tuple[str, ...] = ("text",),
        min_context_tokens: int = 1,
        require_tool_calling: bool = False,
        require_streaming: bool = False,
        preferred_model: str | None = None,
        provider_order: tuple[str, ...] = (),
        local_only: bool = False,
    ) -> ModelRoute:
        if self.selection_mode == "manual":
            if (
                preferred_model is not None
                and preferred_model != self.selected_model_id
            ):
                from .errors import ModelSelectionError

                raise ModelSelectionError(
                    "The requested model conflicts with the manually selected model."
                )
            preferred_model = self.selected_model_id

        candidates: list[ModelDescriptor] = []

        for descriptor in self.registry.list_models():
            if not descriptor.enabled:
                continue
            if local_only and not descriptor.local:
                continue
            if (
                self.selection_mode == "manual"
                and descriptor.provider != self.selected_provider
            ):
                continue
            if (
                preferred_model is not None
                and descriptor.model_id != preferred_model
            ):
                continue
            if not descriptor.capabilities.supports(
                required_modalities,
                min_context_tokens=min_context_tokens,
                require_tool_calling=require_tool_calling,
                require_streaming=require_streaming,
            ):
                continue
            candidates.append(descriptor)

        if not candidates:
            raise NoCompatibleModel(
                "No enabled model satisfies the requested constraints."
            )

        provider_rank = {
            provider: index for index, provider in enumerate(provider_order)
        }
        candidates.sort(
            key=lambda item: (
                provider_rank.get(item.provider, len(provider_rank)),
                item.priority,
                item.model_id,
            )
        )

        selected = candidates[0]
        return ModelRoute(
            model_id=selected.model_id,
            provider=selected.provider,
            local=selected.local,
            reason=(
                "manual_selection"
                if self.selection_mode == "manual"
                else "capability_match"
            ),
        )

    def generate(
        self,
        request: ModelRequest,
        *,
        preferred_model: str | None = None,
        local_only: bool = False,
        min_context_tokens: int = 1,
        require_tool_calling: bool = False,
    ) -> ModelResponse:
        route = self.select(
            preferred_model=preferred_model,
            local_only=local_only,
            min_context_tokens=min_context_tokens,
            require_tool_calling=(
                require_tool_calling or bool(request.tools)
            ),
        )
        _, adapter = self.registry.get(route.model_id)
        response = adapter.generate(request)

        if not isinstance(response, ModelResponse):
            raise TypeError("Model adapter must return ModelResponse")
        if response.model_id != route.model_id:
            raise ValueError("Adapter returned an unexpected model_id")
        if response.provider != route.provider:
            raise ValueError("Adapter returned an unexpected provider")

        return response
