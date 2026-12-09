"""Structured result returned by SINDEN agent runs."""

from dataclasses import dataclass
from typing import Any

from ..cognition.planner import ExecutionPlan
from ..kernel.state import TaskState, TaskStatus
from ..llm.interface import ModelResponse
from .orchestration.protocol import (
    OrchestrationStatus,
    ToolOutcome,
)
from .orchestration.trace import ExecutionTrace


@dataclass(frozen=True)
class AgentResult:
    """Backward-compatible result with optional orchestration details."""

    # Original public contract. Keep field names and order unchanged.
    session_id: str
    task: TaskState
    plan: ExecutionPlan
    response: ModelResponse | None
    token_usage: int

    # Optional orchestration extensions.
    orchestration_status: OrchestrationStatus | None = None
    execution_trace: ExecutionTrace | None = None
    tool_outcomes: tuple[ToolOutcome, ...] = ()
    iterations: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError("session_id must be a non-empty string.")

        if not isinstance(self.task, TaskState):
            raise TypeError("task must be a TaskState.")

        if not isinstance(self.plan, ExecutionPlan):
            raise TypeError("plan must be an ExecutionPlan.")

        if self.response is not None and not isinstance(
            self.response, ModelResponse
        ):
            raise TypeError("response must be a ModelResponse or None.")

        if (
            isinstance(self.token_usage, bool)
            or not isinstance(self.token_usage, int)
            or self.token_usage < 0
        ):
            raise ValueError("token_usage must be a non-negative integer.")

        if (
            self.orchestration_status is not None
            and not isinstance(
                self.orchestration_status, OrchestrationStatus
            )
        ):
            raise TypeError(
                "orchestration_status must be an OrchestrationStatus or None."
            )

        if (
            self.execution_trace is not None
            and not isinstance(self.execution_trace, ExecutionTrace)
        ):
            raise TypeError(
                "execution_trace must be an ExecutionTrace or None."
            )

        outcomes = tuple(self.tool_outcomes)
        if any(not isinstance(item, ToolOutcome) for item in outcomes):
            raise TypeError("tool_outcomes must contain ToolOutcome values.")

        call_ids = [item.call_id for item in outcomes]
        if len(call_ids) != len(set(call_ids)):
            raise ValueError("tool_outcomes contains duplicate call IDs.")

        object.__setattr__(self, "tool_outcomes", outcomes)

        if (
            isinstance(self.iterations, bool)
            or not isinstance(self.iterations, int)
            or self.iterations < 0
        ):
            raise ValueError("iterations must be a non-negative integer.")

    @property
    def succeeded(self) -> bool:
        """Legacy success semantics: kernel task succeeded."""
        return self.task.status is TaskStatus.SUCCEEDED

    @property
    def effective_orchestration_status(self) -> OrchestrationStatus:
        """Return explicit orchestration status or a legacy-derived value."""
        if self.orchestration_status is not None:
            return self.orchestration_status

        if self.task.status is TaskStatus.SUCCEEDED:
            return OrchestrationStatus.SUCCEEDED

        if self.task.status is TaskStatus.CANCELLED:
            return OrchestrationStatus.CANCELLED

        if self.task.status is TaskStatus.WAITING:
            return OrchestrationStatus.WAITING_APPROVAL

        if self.task.status is TaskStatus.FAILED:
            return OrchestrationStatus.FAILED

        return OrchestrationStatus.RUNNING

    @property
    def orchestration_succeeded(self) -> bool:
        """Success of the complete orchestration, not merely the kernel task."""
        return (
            self.effective_orchestration_status
            is OrchestrationStatus.SUCCEEDED
        )

    def to_dict(self) -> dict[str, Any]:
        response = None
        if self.response is not None:
            response = {
                "text": self.response.text,
                "model_id": self.response.model_id,
                "provider": self.response.provider,
                "input_tokens": self.response.input_tokens,
                "output_tokens": self.response.output_tokens,
                "finish_reason": self.response.finish_reason,
                "metadata": dict(self.response.metadata),
                "tool_calls": [
                    call.to_dict() for call in self.response.tool_calls
                ],
            }

        return {
            "session_id": self.session_id,
            "task": {
                "task_id": self.task.task_id,
                "goal": self.task.goal,
                "status": self.task.status.value,
                "current_step": self.task.current_step,
                "output": self.task.output,
                "error": self.task.error,
                "history": list(self.task.history),
            },
            "plan": self.plan.to_dict(),
            "response": response,
            "token_usage": self.token_usage,
            "orchestration": {
                "status": self.effective_orchestration_status.value,
                "iterations": self.iterations,
                "tool_outcomes": [
                    outcome.to_dict() for outcome in self.tool_outcomes
                ],
                "execution_trace": (
                    self.execution_trace.to_dict()
                    if self.execution_trace is not None
                    else None
                ),
            },
        }
