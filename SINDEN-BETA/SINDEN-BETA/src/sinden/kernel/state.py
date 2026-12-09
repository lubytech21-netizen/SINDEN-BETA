"""Task lifecycle and state transitions for the SINDEN kernel."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from sinden.runtime import ExecutionContext


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class TaskStatus(str, Enum):
    CREATED = "created"
    READY = "ready"
    RUNNING = "running"
    WAITING = "waiting"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class InvalidTransition(ValueError):
    """Raised when a task attempts an illegal lifecycle transition."""


_ALLOWED_TRANSITIONS = {
    TaskStatus.CREATED: {TaskStatus.READY, TaskStatus.CANCELLED},
    TaskStatus.READY: {TaskStatus.RUNNING, TaskStatus.CANCELLED},
    TaskStatus.RUNNING: {
        TaskStatus.WAITING,
        TaskStatus.SUCCEEDED,
        TaskStatus.FAILED,
        TaskStatus.CANCELLED,
    },
    TaskStatus.WAITING: {
        TaskStatus.READY,
        TaskStatus.FAILED,
        TaskStatus.CANCELLED,
    },
    TaskStatus.SUCCEEDED: set(),
    TaskStatus.FAILED: set(),
    TaskStatus.CANCELLED: set(),
}


@dataclass
class TaskState:
    goal: str
    task_id: str = field(default_factory=lambda: str(uuid4()))
    status: TaskStatus = TaskStatus.CREATED
    current_step: int = 0
    output: Any = None
    error: str | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    history: list[dict[str, Any]] = field(default_factory=list)
    execution_context: ExecutionContext | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.goal, str) or not self.goal.strip():
            raise ValueError("goal must be a non-empty string")
        self.goal = self.goal.strip()

    def bind_execution_context(self, context: ExecutionContext) -> None:
        """Bind one trusted execution context to this task exactly once."""
        if not isinstance(context, ExecutionContext):
            raise TypeError("context must be an ExecutionContext")
        if context.task_id != self.task_id:
            raise ValueError(
                "ExecutionContext task_id must match TaskState.task_id"
            )
        if self.execution_context is not None:
            if self.execution_context is context:
                return
            raise InvalidTransition(
                "Task already has a bound ExecutionContext"
            )
        if self.status is not TaskStatus.CREATED:
            raise InvalidTransition(
                "ExecutionContext must be bound before task start"
            )
        self.execution_context = context

    @property
    def is_terminal(self) -> bool:
        return self.status in {
            TaskStatus.SUCCEEDED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        }

    def transition(
        self,
        new_status: TaskStatus,
        *,
        output: Any = None,
        error: str | None = None,
    ) -> None:
        if new_status not in _ALLOWED_TRANSITIONS[self.status]:
            raise InvalidTransition(
                f"Cannot transition task from {self.status.value} "
                f"to {new_status.value}"
            )

        previous = self.status
        self.status = new_status
        self.updated_at = utc_now()
        if output is not None:
            self.output = output
        if error is not None:
            self.error = error
        self.history.append({
            "from": previous.value,
            "to": new_status.value,
            "at": self.updated_at.isoformat(),
        })

    def advance_step(self) -> None:
        if self.status != TaskStatus.RUNNING:
            raise InvalidTransition("Only running tasks can advance steps")
        self.current_step += 1
        self.updated_at = utc_now()
