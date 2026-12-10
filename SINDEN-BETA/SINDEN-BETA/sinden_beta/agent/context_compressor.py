from typing import Any

from .context_engine import ContextEngine


class ContextCompressor(ContextEngine):
    """Lossless context manager that preserves the complete message history."""

    def __init__(self):
        self._session_state: dict[str, Any] = {}

    def prepare_context(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not isinstance(messages, list):
            raise TypeError("Messages must be a list.")

        for message in messages:
            if not isinstance(message, dict):
                raise TypeError("Every message must be a dictionary.")

        return [message.copy() for message in messages]

    def reset(self, session_id: str) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("Invalid session ID.")

        self._session_state.pop(session_id, None)
