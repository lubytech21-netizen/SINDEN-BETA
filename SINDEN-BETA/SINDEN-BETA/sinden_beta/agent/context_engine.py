from abc import ABC, abstractmethod
from typing import Any


class ContextEngine(ABC):
    """
    Base interface for pluggable SINDEN-BETA context engines.

    Implementations may compress, summarize, or manage context
    while preserving the original conversation history.
    """

    @abstractmethod
    def prepare_context(
        self,
        messages: list[dict[str, Any]],
        context_limit: int,
        reserved_tokens: int = 0,
    ) -> list[dict[str, Any]]:
        """Prepare messages to fit the available context budget."""
        raise NotImplementedError

    @abstractmethod
    def get_context_usage(
        self,
        messages: list[dict[str, Any]],
    ) -> int:
        """Estimate or calculate token usage for messages."""
        raise NotImplementedError

    @abstractmethod
    def reset(self, session_id: str) -> None:
        """Reset engine-specific state for a session."""
        raise NotImplementedError
