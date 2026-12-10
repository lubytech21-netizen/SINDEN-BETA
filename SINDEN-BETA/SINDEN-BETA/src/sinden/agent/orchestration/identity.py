"""Stable identity contract for one orchestration tool execution."""

from dataclasses import dataclass
import re

from sinden.llm.interface import ToolCall
from sinden.security.approval import payload_digest


_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ExecutionIdentity:
    """Immutable identity binding a tool call to its execution position."""

    trace_id: str
    iteration: int
    call_index: int
    call_id: str
    tool_name: str
    args_hash: str

    def __post_init__(self) -> None:
        for field_name in ("trace_id", "call_id", "tool_name"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")

        for field_name in ("iteration", "call_index"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer.")
            if value < 0:
                raise ValueError(f"{field_name} cannot be negative.")

        if not isinstance(self.args_hash, str):
            raise TypeError("args_hash must be a string.")

        if not _SHA256_PATTERN.fullmatch(self.args_hash):
            raise ValueError("args_hash must be a lowercase SHA-256 digest.")

    @classmethod
    def from_tool_call(
        cls,
        *,
        trace_id: str,
        iteration: int,
        call_index: int,
        call: ToolCall,
    ) -> "ExecutionIdentity":
        """Build identity using the existing approval payload canonicalizer."""
        if not isinstance(call, ToolCall):
            raise TypeError("call must be a ToolCall.")

        arguments = call.to_dict()["arguments"]

        return cls(
            trace_id=trace_id,
            iteration=iteration,
            call_index=call_index,
            call_id=call.id,
            tool_name=call.name,
            args_hash=payload_digest(arguments),
        )
