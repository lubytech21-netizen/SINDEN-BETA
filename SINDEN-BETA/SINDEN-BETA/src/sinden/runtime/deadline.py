"""Absolute monotonic deadlines for end-to-end execution."""

from dataclasses import dataclass
from math import isfinite
from time import monotonic


class DeadlineExceeded(TimeoutError):
    """Raised when an execution deadline has expired."""


@dataclass(frozen=True)
class Deadline:
    """An absolute deadline measured using the monotonic clock."""

    expires_at: float

    def __post_init__(self) -> None:
        if isinstance(self.expires_at, bool) or not isinstance(
            self.expires_at, (int, float)
        ):
            raise TypeError("expires_at must be a finite number.")

        if not isfinite(self.expires_at) or self.expires_at <= 0:
            raise ValueError("expires_at must be finite and positive.")

    @classmethod
    def after(cls, timeout_seconds: float) -> "Deadline":
        if isinstance(timeout_seconds, bool) or not isinstance(
            timeout_seconds, (int, float)
        ):
            raise TypeError("timeout_seconds must be a number.")

        if not isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive.")

        return cls(expires_at=monotonic() + timeout_seconds)

    def remaining(self) -> float:
        return max(0.0, self.expires_at - monotonic())

    @property
    def expired(self) -> bool:
        return self.remaining() <= 0.0

    def check(self) -> None:
        remaining = self.remaining()
        if remaining <= 0.0:
            raise DeadlineExceeded("Execution deadline exceeded.")
