"""Cumulative limits for one orchestration run."""

from dataclasses import dataclass


@dataclass(frozen=True)
class OrchestrationLimits:
    max_model_iterations: int = 8
    max_tool_calls: int = 32
    max_tokens: int = 8192
    max_replans: int = 3

    def __post_init__(self) -> None:
        values = {
            "max_model_iterations": self.max_model_iterations,
            "max_tool_calls": self.max_tool_calls,
            "max_tokens": self.max_tokens,
            "max_replans": self.max_replans,
        }

        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value < 0:
                raise ValueError(f"{name} cannot be negative.")

        if self.max_model_iterations < 1:
            raise ValueError("max_model_iterations must be at least 1.")
