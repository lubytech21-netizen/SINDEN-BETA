"""Bridge between SINDEN and a future native inference backend."""

from collections.abc import Callable

from ..errors import ModelUnavailable
from ..interface import ModelRequest, ModelResponse


class NativeModelAdapter:
    """Wraps a native inference callable without owning model weights.

    The actual native checkpoint, tokenizer and inference engine must
    be supplied by the caller. This adapter does not pretend that a
    native model exists when no backend has been loaded.
    """

    def __init__(
        self,
        model_id: str = "sinden-native",
        backend: Callable[[ModelRequest], ModelResponse] | None = None,
    ) -> None:
        self._model_id = model_id
        self._backend = backend

    @property
    def provider(self) -> str:
        return "sinden-native"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def ready(self) -> bool:
        return self._backend is not None

    def generate(self, request: ModelRequest) -> ModelResponse:
        if self._backend is None:
            raise ModelUnavailable(
                "SINDEN native inference backend is not loaded."
            )
        response = self._backend(request)
        if not isinstance(response, ModelResponse):
            raise TypeError("Native backend must return ModelResponse")
        return response
