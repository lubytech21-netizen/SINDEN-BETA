"""Model registry owned by SINDEN."""

from dataclasses import dataclass
from threading import RLock

from .capabilities import ModelCapabilities
from .interface import ModelAdapter


@dataclass(frozen=True)
class ModelDescriptor:
    model_id: str
    provider: str
    capabilities: ModelCapabilities
    local: bool = False
    priority: int = 100
    enabled: bool = True


class ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, tuple[ModelDescriptor, ModelAdapter]] = {}
        self._lock = RLock()

    def register(
        self,
        descriptor: ModelDescriptor,
        adapter: ModelAdapter,
    ) -> None:
        if not descriptor.model_id or not descriptor.provider:
            raise ValueError("model_id and provider are required")
        if adapter.model_id != descriptor.model_id:
            raise ValueError("Adapter model_id does not match descriptor")
        if adapter.provider != descriptor.provider:
            raise ValueError("Adapter provider does not match descriptor")

        with self._lock:
            if descriptor.model_id in self._models:
                raise ValueError(
                    f"Model already registered: {descriptor.model_id}"
                )
            self._models[descriptor.model_id] = (descriptor, adapter)

    def unregister(self, model_id: str) -> bool:
        with self._lock:
            return self._models.pop(model_id, None) is not None

    def get(
        self,
        model_id: str,
    ) -> tuple[ModelDescriptor, ModelAdapter]:
        with self._lock:
            try:
                return self._models[model_id]
            except KeyError:
                raise KeyError(f"Unknown model: {model_id}") from None

    def list_models(self) -> list[ModelDescriptor]:
        with self._lock:
            return [
                descriptor
                for descriptor, _ in self._models.values()
            ]
