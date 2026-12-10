"""Sequential execution of one model-proposed tool-call batch."""

from dataclasses import replace

from sinden.llm.interface import ToolCall, ToolDefinition
from sinden.runtime.context import ExecutionContext
from sinden.runtime.cancellation import ExecutionCancelled
from sinden.runtime.deadline import DeadlineExceeded

from .limits import OrchestrationLimits
from .protocol import (
    SecurityPipeline,
    ToolBatchResult,
    ToolOutcome,
    ToolOutcomeStatus,
)
from .trace import ExecutionTrace


class SequentialToolExecutor:
    """Execute tool calls sequentially through the trusted security pipeline.

    This component never invokes tool handlers directly. It preserves the
    original model response order and records skipped calls after fail-stop.
    """

    def __init__(
        self,
        pipeline: SecurityPipeline,
        trace: ExecutionTrace,
        limits: OrchestrationLimits | None = None,
    ) -> None:
        if not callable(getattr(pipeline, "execute_once", None)):
            raise TypeError("pipeline must implement execute_once().")

        if not isinstance(trace, ExecutionTrace):
            raise TypeError("trace must be an ExecutionTrace.")

        if limits is None:
            limits = OrchestrationLimits()

        if not isinstance(limits, OrchestrationLimits):
            raise TypeError("limits must be OrchestrationLimits.")

        self.pipeline = pipeline
        self.trace = trace
        self.limits = limits

    @staticmethod
    def _validate_inputs(
        calls: tuple[ToolCall, ...],
        offered_tools: tuple[ToolDefinition, ...],
        context: ExecutionContext,
        iteration: int,
        approval_id: str | None,
    ) -> None:
        if not calls:
            raise ValueError("calls cannot be empty.")

        if any(not isinstance(call, ToolCall) for call in calls):
            raise TypeError("Every call must be a ToolCall.")

        call_ids = [call.id for call in calls]
        if len(call_ids) != len(set(call_ids)):
            raise ValueError("Tool call IDs must be unique.")

        if any(not isinstance(item, ToolDefinition) for item in offered_tools):
            raise TypeError("Every offered tool must be a ToolDefinition.")

        names = [item.name for item in offered_tools]
        if len(names) != len(set(names)):
            raise ValueError("Offered tool names must be unique.")

        if not isinstance(context, ExecutionContext):
            raise TypeError("context must be an ExecutionContext.")

        if (
            isinstance(iteration, bool)
            or not isinstance(iteration, int)
            or iteration < 0
        ):
            raise ValueError("iteration must be a non-negative integer.")

        if approval_id is not None and (
            not isinstance(approval_id, str) or not approval_id.strip()
        ):
            raise ValueError("approval_id must be a non-empty string.")

    @staticmethod
    def _exception_reason(exc: Exception) -> str:
        name = type(exc).__name__.lower()
        if "cancel" in name:
            return "execution_cancelled"
        if "deadline" in name or "timeout" in name:
            return "deadline_exceeded"
        return "execution_context_inactive"

    def _append_skipped(
        self,
        calls: tuple[ToolCall, ...],
        outcomes: list[ToolOutcome],
        *,
        start_index: int,
        iteration: int,
        reason_code: str,
    ) -> None:
        for index in range(start_index, len(calls)):
            call = calls[index]
            outcome = ToolOutcome(
                call_id=call.id,
                tool_name=call.name,
                status=ToolOutcomeStatus.SKIPPED,
                reason_code=reason_code,
                call_index=index,
            )
            outcomes.append(outcome)
            self.trace.append(
                "tool_call_skipped",
                iteration=iteration,
                payload={
                    "call_id": call.id,
                    "tool_name": call.name,
                    "call_index": index,
                    "reason_code": reason_code,
                },
            )

    def execute(
        self,
        calls: tuple[ToolCall, ...],
        *,
        offered_tools: tuple[ToolDefinition, ...],
        context: ExecutionContext,
        iteration: int,
        approval_id: str | None = None,
    ) -> ToolBatchResult:
        """Execute one batch in original order, stopping on unsafe outcomes."""

        calls = tuple(calls)
        offered_tools = tuple(offered_tools)

        self._validate_inputs(
            calls,
            offered_tools,
            context,
            iteration,
            approval_id,
        )

        if context.trace_id != self.trace.trace_id:
            raise ValueError("ExecutionContext and trace IDs must match.")

        if len(calls) > self.limits.max_tool_calls:
            raise RuntimeError("Tool call batch limit exceeded.")

        outcomes: list[ToolOutcome] = []
        stopped_reason: str | None = None

        for index, call in enumerate(calls):
            try:
                context.check_active()
            except (ExecutionCancelled, DeadlineExceeded) as exc:
                stopped_reason = self._exception_reason(exc)
                self.trace.append(
                    "tool_batch_stopped",
                    iteration=iteration,
                    payload={
                        "call_index": index,
                        "reason_code": stopped_reason,
                        "error": str(exc) or type(exc).__name__,
                    },
                )
                self._append_skipped(
                    calls,
                    outcomes,
                    start_index=index,
                    iteration=iteration,
                    reason_code=stopped_reason,
                )
                break

            self.trace.append(
                "tool_call_started",
                iteration=iteration,
                payload={
                    "call_id": call.id,
                    "tool_name": call.name,
                    "call_index": index,
                },
            )

            try:
                result = self.pipeline.execute_once(
                    call,
                    offered_tools=offered_tools,
                    context=context,
                    iteration=iteration,
                    call_index=index,
                    approval_id=approval_id,
                )

                if not isinstance(result, ToolOutcome):
                    raise TypeError(
                        "SecurityPipeline returned a non-ToolOutcome result."
                    )

                if result.call_id != call.id or result.tool_name != call.name:
                    raise ValueError(
                        "SecurityPipeline result identity does not match "
                        "the submitted ToolCall."
                    )

                if result.status is ToolOutcomeStatus.SKIPPED:
                    raise ValueError(
                        "SecurityPipeline cannot return SKIPPED for an "
                        "executed call."
                    )

                outcome = replace(result, call_index=index)

            except Exception as exc:
                # Execution may have produced a side effect before raising.
                # Therefore, never classify an unexpected pipeline exception
                # as a safe retryable failure.
                outcome = ToolOutcome(
                    call_id=call.id,
                    tool_name=call.name,
                    status=ToolOutcomeStatus.OUTCOME_UNKNOWN,
                    error=(
                        f"{type(exc).__name__}: "
                        f"{str(exc) or 'pipeline execution failed'}"
                    ),
                    reason_code="pipeline_exception",
                    call_index=index,
                )

            outcomes.append(outcome)

            self.trace.append(
                "tool_call_completed",
                iteration=iteration,
                payload={
                    "call_id": outcome.call_id,
                    "tool_name": outcome.tool_name,
                    "call_index": index,
                    "status": outcome.status.value,
                    "audit_id": outcome.audit_id,
                    "reason_code": outcome.reason_code,
                },
            )

            if outcome.status is not ToolOutcomeStatus.COMPLETED:
                stopped_reason = (
                    outcome.reason_code
                    or outcome.status.value
                )
                self.trace.append(
                    "tool_batch_stopped",
                    iteration=iteration,
                    payload={
                        "call_index": index,
                        "reason_code": stopped_reason,
                        "status": outcome.status.value,
                    },
                )
                self._append_skipped(
                    calls,
                    outcomes,
                    start_index=index + 1,
                    iteration=iteration,
                    reason_code="prior_call_stopped_batch",
                )
                break

        batch = ToolBatchResult(
            trace_id=context.trace_id,
            iteration=iteration,
            outcomes=tuple(outcomes),
            stopped_reason=stopped_reason,
        )

        self.trace.append(
            "tool_batch_completed",
            iteration=iteration,
            payload={
                "status": batch.status.value,
                "outcome_count": len(batch.outcomes),
                "stopped_reason": batch.stopped_reason,
            },
        )

        return batch
