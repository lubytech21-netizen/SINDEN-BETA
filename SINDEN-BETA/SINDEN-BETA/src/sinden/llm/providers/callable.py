"""Adapter for a user-supplied synchronous generation function."""

from collections.abc import Callable
from typing import Any

from ..interface import ModelRequest, ModelResponse


class CallableModelAdapter:
    def __init__(
        self,
        provider: str,
        model_id: str,
        generate_fn: Callable[[ModelRequest], ModelResponse],
    ) -> None:
        if not provider or not model_id or not callable(generate_fn):
            raise ValueError("provider, model_id and callable are required")
        self._provider = provider
        self._model_id = model_id
        self._generate_fn = generate_fn

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model_id(self) -> str:
        return self._model_id

    def generate(self, request: ModelRequest) -> ModelResponse:
        result: Any = self._generate_fn(request)
        if not isinstance(result, ModelResponse):
            raise TypeError("generate_fn must return ModelResponse")
        return result
