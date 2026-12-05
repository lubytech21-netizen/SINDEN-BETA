from typing import Any

from .context_engine import ContextEngine


class ContextCompressor(ContextEngine):
    """Built-in context manager with conservative history truncation."""

    def __init__(self):
        self._session_state: dict[str, Any] = {}

    @staticmethod
    def _estimate_text_tokens(text: str) -> int:
        # Conservative fallback estimate; replaceable by model tokenizer.
        return max(1, (len(text) + 2) // 3) if text else 0

    def get_context_usage(
        self,
        messages: list[dict[str, Any]],
    ) -> int:
        total = 0

        for message in messages:
            total += 4
            for value in message.values():
                if isinstance(value, str):
                    total += self._estimate_text_tokens(value)
                else:
                    total += self._estimate_text_tokens(str(value))

        return total

    def prepare_context(
        self,
        messages: list[dict[str, Any]],
        context_limit: int,
        reserved_tokens: int = 0,
    ) -> list[dict[str, Any]]:
        if context_limit <= 0 or reserved_tokens < 0:
            raise ValueError("Invalid context budget.")

        budget = context_limit - reserved_tokens
        if budget <= 0:
            raise ValueError("Reserved tokens exceed context limit.")

        if self.get_context_usage(messages) <= budget:
            return list(messages)

        system_messages = [
            message for message in messages
            if message.get("role") == "system"
        ]

        other_messages = [
            message for message in messages
            if message.get("role") != "system"
        ]

        selected = []
        used = self.get_context_usage(system_messages)

        if used > budget:
            raise ValueError("System messages exceed context budget.")

        for message in reversed(other_messages):
            cost = self.get_context_usage([message])

            if used + cost > budget:
                break

            selected.append(message)
            used += cost

        selected.reverse()
        result = system_messages + selected

        self._session_state["last_usage"] = used
        self._session_state["last_message_count"] = len(result)

        return result

    def reset(self, session_id: str) -> None:
        self._session_state.pop(session_id, None)
