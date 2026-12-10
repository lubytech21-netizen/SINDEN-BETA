"""Model-independent execution loop for SINDEN tasks."""

from dataclasses import dataclass
from typing import Any, Callable, Protocol

from sinden.runtime import ExecutionCancelled, ExecutionContext

from .budget import BudgetExceeded, BudgetLimits, BudgetTracker
from .state import TaskState, TaskStatus


@dataclass(frozen=True)
class StepResult:
    done: bool = False
    output: Any = None
    tokens_used: int = 0
    terminal_status: TaskStatus | None = None

    def __post_init__(self) -> None:
        if self.terminal_status is not None:
            if not isinstance(self.terminal_status, TaskStatus):
                raise TypeError("terminal_status must be a TaskStatus or None.")
            if self.terminal_status not in {
                TaskStatus.WAITING,
                TaskStatus.SUCCEEDED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            }:
                raise ValueError("terminal_status must be a valid final task status.")
            if not self.done:
                raise ValueError("terminal_status requires done=True.")


class StepRunner(Protocol):
    def __call__(self, task: TaskState) -> StepResult: ...


class KernelLoop:
    """Runs task steps with optional shared execution constraints."""

    def run(
        self,
        goal: str,
        step_runner: StepRunner,
        *,
        budget_limits: BudgetLimits | None = None,
        cancel_check: Callable[[], bool] | None = None,
        execution_context: ExecutionContext | None = None,
    ) -> TaskState:
        if execution_context is not None and not isinstance(
            execution_context, ExecutionContext
        ):
            raise TypeError("execution_context must be an ExecutionContext.")

        task = TaskState(goal=goal)
        if execution_context is not None:
            bound_context = execution_context.with_task_id(task.task_id)
            task.bind_execution_context(bound_context)

        budget = BudgetTracker(
            budget_limits,
            deadline=(
                execution_context.deadline
                if execution_context is not None
                else None
            ),
        )

        task.transition(TaskStatus.READY)
        task.transition(TaskStatus.RUNNING)

        try:
            while True:
                if cancel_check is not None and cancel_check():
                    task.transition(TaskStatus.CANCELLED)
                    return task

                if execution_context is not None:
                    try:
                        execution_context.check_active()
                    except ExecutionCancelled as exc:
                        task.transition(TaskStatus.CANCELLED, error=str(exc))
                        return task

                budget.consume_step()
                task.advance_step()

                result = step_runner(task)

                if not isinstance(result, StepResult):
                    raise TypeError("step_runner must return StepResult")

                # Recheck cancellation/deadline after potentially blocking work.
                if execution_context is not None:
                    try:
                        execution_context.check_active()
                    except ExecutionCancelled as exc:
                        task.transition(TaskStatus.CANCELLED, error=str(exc))
                        return task

                budget.consume_tokens(result.tokens_used)

                if result.done:
                    final_status = result.terminal_status or TaskStatus.SUCCEEDED
                    task.transition(final_status, output=result.output)
                    return task

        except BudgetExceeded as exc:
            task.transition(TaskStatus.FAILED, error=str(exc))
            return task
        except Exception as exc:
            task.transition(
                TaskStatus.FAILED,
                error=f"{type(exc).__name__}: {exc}",
            )
            return task
