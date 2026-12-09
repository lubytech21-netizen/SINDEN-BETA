"""Provider-independent context preparation."""

from copy import deepcopy
from typing import Any, Protocol


class ContextEngine(Protocol):
    def prepare_context(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]: ...

    def reset(self, session_id: str) -> None: ...


class ContextManager:
    """Delegates context preparation while enforcing lossless ordering."""

    def __init__(self, engine: ContextEngine | None = None) -> None:
        self.engine = engine

    def prepare(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not isinstance(messages, list):
            raise TypeError("messages must be a list.")

        if any(not isinstance(message, dict) for message in messages):
            raise TypeError("Every message must be a dictionary.")

        original = deepcopy(messages)

        if self.engine is None:
            return original

        prepared = self.engine.prepare_context(deepcopy(original))

        if not isinstance(prepared, list):
            raise TypeError("Context engine must return a list.")

        if prepared != original:
            raise ValueError(
                "Context engine violated the lossless message contract."
            )

        return deepcopy(prepared)

    def reset(self, session_id: str) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")

        if self.engine is not None:
            self.engine.reset(session_id)
