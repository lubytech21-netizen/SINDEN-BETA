from abc import ABC, abstractmethod
from typing import Any


class ContextEngine(ABC):
    """
    Base interface for lossless SINDEN-BETA context engines.

    Context engines must preserve every supplied message
    and maintain the original message order.
    """

    @abstractmethod
    def prepare_context(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Prepare context without token-based truncation."""
        raise NotImplementedError

    @abstractmethod
    def reset(self, session_id: str) -> None:
        """Reset engine-specific state for a session."""
        raise NotImplementedError
