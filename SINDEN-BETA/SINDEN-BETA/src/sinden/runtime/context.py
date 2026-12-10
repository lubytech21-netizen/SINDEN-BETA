"""Immutable execution identity and shared runtime constraints."""

from dataclasses import dataclass, field, replace

from sinden.security.scope import ExecutionScope

from .cancellation import CancellationToken
from .deadline import Deadline, DeadlineExceeded


@dataclass(frozen=True)
class ExecutionContext:
    """Trusted execution metadata shared across the SINDEN lifecycle.

    The context is immutable. Its CancellationToken is intentionally mutable
    and shared so trusted components can signal cancellation.
    """

    trace_id: str
    requester_id: str
    scope: ExecutionScope
    deadline: Deadline
    session_id: str | None = None
    task_id: str | None = None
    cancellation: CancellationToken = field(default_factory=CancellationToken)
    max_steps: int = 32
    max_tokens: int | None = 8192
    agent_id: str | None = None

    def __post_init__(self) -> None:
        self._validate_required_string("trace_id", self.trace_id)
        self._validate_required_string("requester_id", self.requester_id)

        if self.session_id is not None:
            self._validate_required_string("session_id", self.session_id)

        if self.task_id is not None:
            self._validate_required_string("task_id", self.task_id)

        if self.agent_id is not None:
            self._validate_required_string("agent_id", self.agent_id)

        if not isinstance(self.scope, ExecutionScope):
            raise TypeError("scope must be an ExecutionScope.")

        if not isinstance(self.scope.name, str) or not self.scope.name.strip():
            raise ValueError("scope.name must be a non-empty string.")

        if self.scope.workspace is not None and not isinstance(
            self.scope.workspace, str
        ):
            raise TypeError("scope.workspace must be a string or None.")

        if self.scope.target is not None and not isinstance(
            self.scope.target, str
        ):
            raise TypeError("scope.target must be a string or None.")

        if not isinstance(self.deadline, Deadline):
            raise TypeError("deadline must be a Deadline.")

        if not isinstance(self.cancellation, CancellationToken):
            raise TypeError("cancellation must be a CancellationToken.")

        if (
            isinstance(self.max_steps, bool)
            or not isinstance(self.max_steps, int)
            or self.max_steps < 1
        ):
            raise ValueError("max_steps must be an integer of at least 1.")

        if self.max_tokens is not None and (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens < 0
        ):
            raise ValueError("max_tokens must be a non-negative integer or None.")

    @staticmethod
    def _validate_required_string(name: str, value: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string.")

    @property
    def deadline_monotonic(self) -> float:
        return self.deadline.expires_at

    def remaining_seconds(self) -> float:
        return self.deadline.remaining()

    def check_active(self) -> None:
        """Raise if cancellation or the shared deadline has been reached."""
        self.cancellation.raise_if_cancelled()
        self.deadline.check()

    def with_task_id(self, task_id: str) -> "ExecutionContext":
        """Return a context bound to one Kernel task ID.

        A task ID can be bound once. Rebinding to a different task is rejected.
        """
        self._validate_required_string("task_id", task_id)

        if self.task_id is not None:
            if self.task_id != task_id:
                raise ValueError("ExecutionContext is already bound to another task.")
            return self

        return replace(self, task_id=task_id)
