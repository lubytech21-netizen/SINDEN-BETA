"""Execution budgets for kernel tasks."""

from dataclasses import dataclass
from math import isfinite
from time import monotonic

from sinden.runtime import Deadline, DeadlineExceeded


class BudgetExceeded(RuntimeError):
    """Raised when a task exceeds an execution budget."""


@dataclass(frozen=True)
class BudgetLimits:
    max_steps: int = 32
    max_tokens: int | None = 8192
    timeout_seconds: float = 300.0

    def __post_init__(self) -> None:
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps < 1:
            raise ValueError("max_steps must be an integer of at least 1")

        if self.max_tokens is not None and (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens < 0
        ):
            raise ValueError("max_tokens must be a non-negative integer or None")

        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be finite and positive")


class BudgetTracker:
    def __init__(
        self,
        limits: BudgetLimits | None = None,
        *,
        deadline: Deadline | None = None,
    ) -> None:
        self.limits = limits or BudgetLimits()

        if deadline is not None and not isinstance(deadline, Deadline):
            raise TypeError("deadline must be a Deadline or None")

        self.deadline = deadline
        self.steps_used = 0
        self.tokens_used = 0
        self.started_at = monotonic()
        self._local_expires_at = self.started_at + self.limits.timeout_seconds

    def check_time(self) -> None:
        if monotonic() >= self._local_expires_at:
            raise BudgetExceeded(
                f"Time budget exceeded ({self.limits.timeout_seconds}s)"
            )

        if self.deadline is not None:
            try:
                self.deadline.check()
            except DeadlineExceeded as exc:
                raise BudgetExceeded(str(exc)) from exc

    def remaining_seconds(self) -> float:
        local_remaining = max(0.0, self._local_expires_at - monotonic())

        if self.deadline is None:
            return local_remaining

        return min(local_remaining, self.deadline.remaining())

    def consume_step(self) -> None:
        self.check_time()

        if self.steps_used >= self.limits.max_steps:
            raise BudgetExceeded(
                f"Step budget exceeded ({self.limits.max_steps})"
            )

        self.steps_used += 1

    def consume_tokens(self, count: int) -> None:
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("Token usage must be a non-negative integer")

        self.check_time()
        new_total = self.tokens_used + count

        if self.limits.max_tokens is not None and new_total > self.limits.max_tokens:
            raise BudgetExceeded(
                f"Token budget exceeded ({self.limits.max_tokens})"
            )

        self.tokens_used = new_total
