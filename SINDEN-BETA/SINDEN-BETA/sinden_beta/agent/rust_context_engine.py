from typing import Any

import sinden_core

from .context_engine import ContextEngine


class RustContextEngine(ContextEngine):
    """Lossless context preparation powered by SINDEN Rust Core."""

    def prepare_context(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        return sinden_core.prepare_context(messages)

    def reset(self, session_id: str) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("Invalid session ID.")
