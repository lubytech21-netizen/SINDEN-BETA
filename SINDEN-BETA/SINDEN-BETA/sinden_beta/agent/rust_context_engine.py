from typing import Any

import sinden_core

from .context_engine import ContextEngine


class RustContextEngine(ContextEngine):
    """Context engine powered by the SINDEN Rust Core."""

    def get_context_usage(
        self,
        messages: list[dict[str, Any]],
    ) -> int:
        return sum(
            sinden_core.estimate_message_cost(message)
            for message in messages
        )

    def prepare_context(
        self,
        messages: list[dict[str, Any]],
        context_limit: int,
        reserved_tokens: int = 0,
    ) -> list[dict[str, Any]]:
        if context_limit <= 0 or reserved_tokens < 0:
            raise ValueError("Invalid context budget.")

        if reserved_tokens >= context_limit:
            raise ValueError("Reserved tokens exceed context limit.")

        return sinden_core.select_context(
            messages,
            context_limit,
            reserved_tokens,
        )

    def reset(self, session_id: str) -> None:
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("Invalid session ID.")
