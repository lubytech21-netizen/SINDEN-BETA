"""Bounded model/tool orchestration coordinator."""

from collections.abc import Mapping
from typing import Any

from sinden.llm.interface import ModelRequest, ModelResponse, ToolCall, ToolDefinition
from sinden.runtime import ExecutionContext, ExecutionCancelled, DeadlineExceeded
from .limits import OrchestrationLimits
from .protocol import (
    OrchestrationStatus,
    ToolBatchResult,
    ToolOutcome,
    ToolOutcomeStatus,
)
from .sequential import SequentialToolExecutor
from .state import OrchestrationState


def _estimate_tokens(value: Any) -> int:
    """Character-based fallback when a provider omits token usage."""
    if value is None:
        return 0
    text = value if isinstance(value, str) else repr(value)
    return (len(text) + 3) // 4


def _estimate_message_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(4 + _estimate_tokens(message) for message in messages)


class ToolCycleCoordinator:
    """Coordinate model iterations and secure sequential tool execution."""

    def __init__(
        self,
        router: Any,
        registry: Any,
        executor: SequentialToolExecutor,
        limits: OrchestrationLimits | None = None,
    ) -> None:
        if not callable(getattr(router, "generate", None)):
            raise TypeError("router must implement generate().")
        if not callable(getattr(registry, "list_tools", None)):
            raise TypeError("registry must implement list_tools().")
        if not isinstance(executor, SequentialToolExecutor):
            raise TypeError("executor must be a SequentialToolExecutor.")

        self.router = router
        self.registry = registry
        self.executor = executor
        self.limits = limits or OrchestrationLimits()

        if not isinstance(self.limits, OrchestrationLimits):
            raise TypeError("limits must be OrchestrationLimits.")

    @staticmethod
    def _plain_schema(value: Any) -> Any:
        """Convert immutable registry schema containers to plain JSON values."""
        if isinstance(value, Mapping):
            return {
                key: ToolCycleCoordinator._plain_schema(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [
                ToolCycleCoordinator._plain_schema(item)
                for item in value
            ]
        return value

    def _offered_tools(self) -> tuple[ToolDefinition, ...]:
        """Expose public tool definitions, never handlers or security metadata."""
        definitions = []
        for spec in self.registry.list_tools():
            definitions.append(
                ToolDefinition(
                    name=spec.name,
                    description=spec.description,
                    input_schema=self._plain_schema(spec.input_schema),
                )
            )
        return tuple(definitions)

    @staticmethod
    def _validate_messages(messages: list[dict[str, Any]]) -> None:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list.")
        if any(not isinstance(message, dict) for message in messages):
            raise TypeError("Every message must be a dictionary.")

    @staticmethod
    def _append_assistant_tool_calls(
        state: OrchestrationState,
        response: ModelResponse,
    ) -> None:
        state.messages.append(
            {
                "role": "assistant",
                "content": response.text,
                "tool_calls": [call.to_dict() for call in response.tool_calls],
            }
        )

    @staticmethod
    def _append_tool_results(
        state: OrchestrationState,
        outcomes: tuple[ToolOutcome, ...],
    ) -> None:
        for outcome in outcomes:
            state.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": outcome.call_id,
                    "name": outcome.tool_name,
                    "content": {
                        "status": outcome.status.value,
                        "output": outcome.to_dict()["output"],
                        "error": outcome.error,
                        "reason_code": outcome.reason_code,
                    },
                }
            )

    @staticmethod
    def _skipped_outcome(call: ToolCall, index: int, reason: str) -> ToolOutcome:
        return ToolOutcome(
            call_id=call.id,
            tool_name=call.name,
            status=ToolOutcomeStatus.SKIPPED,
            reason_code=reason,
            call_index=index,
        )

    def _execute_batch(
        self,
        state: OrchestrationState,
        calls: tuple[ToolCall, ...],
        offered_tools: tuple[ToolDefinition, ...],
        context: ExecutionContext,
        approval_id: str | None,
    ) -> ToolBatchResult:
        # Reject reused IDs before any tool can execute.
        previous_ids = {item.call_id for item in state.tool_outcomes}
        batch_ids = [call.id for call in calls]

        if len(batch_ids) != len(set(batch_ids)):
            raise ValueError("Duplicate tool call IDs in model batch.")
        if previous_ids.intersection(batch_ids):
            raise ValueError(
                "Tool call ID was already used in this orchestration."
            )

        remaining = self.limits.max_tool_calls - state.tool_call_count
        executor_limit = self.executor.limits.max_tool_calls
        allowed_count = min(max(remaining, 0), executor_limit)

        executable = calls[:allowed_count]
        overflow = calls[allowed_count:]

        if executable:
            batch = self.executor.execute(
                executable,
                offered_tools=offered_tools,
                context=context,
                iteration=state.iteration,
                approval_id=approval_id,
            )
            outcomes = list(batch.outcomes)
            stopped_reason = batch.stopped_reason
        else:
            outcomes = []
            stopped_reason = None

        if overflow:
            reason = (
                "tool_call_limit_exceeded"
                if remaining <= allowed_count
                else "tool_batch_limit_exceeded"
            )
            start_index = len(outcomes)
            outcomes.extend(
                self._skipped_outcome(call, start_index + offset, reason)
                for offset, call in enumerate(overflow)
            )
            stopped_reason = stopped_reason or reason

        if not outcomes:
            raise RuntimeError("No tool outcomes were produced.")

        result = ToolBatchResult(
            trace_id=context.trace_id,
            iteration=state.iteration,
            outcomes=tuple(outcomes),
            stopped_reason=stopped_reason,
        )

        # Count only calls actually attempted by the executor.
        attempted = sum(
            outcome.status is not ToolOutcomeStatus.SKIPPED
            for outcome in result.outcomes
        )
        for _ in range(attempted):
            state.record_tool_call(self.limits.max_tool_calls)

        return result

    def run(
        self,
        messages: list[dict[str, Any]],
        *,
        context: ExecutionContext,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        preferred_model: str | None = None,
        local_only: bool = False,
        min_context_tokens: int = 1,
        approval_id: str | None = None,
    ) -> OrchestrationState:
        """Run until a final response, a security stop, or a configured limit."""
        self._validate_messages(messages)

        if not isinstance(context, ExecutionContext):
            raise TypeError("context must be an ExecutionContext.")
        if context.trace_id != self.executor.trace.trace_id:
            raise ValueError("ExecutionContext and executor trace IDs must match.")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer.")
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
            raise TypeError("temperature must be numeric.")
        if not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2.")
        if approval_id is not None and (
            not isinstance(approval_id, str) or not approval_id.strip()
        ):
            raise ValueError("approval_id must be a non-empty string.")

        state = OrchestrationState(
            trace=self.executor.trace,
            messages=[dict(message) for message in messages],
        )
        offered_tools = self._offered_tools()

        while not state.is_terminal:
            if state.status is not OrchestrationStatus.RUNNING:
                break

            try:
                context.check_active()
                if state.token_usage >= self.limits.max_tokens:
                    state.transition_to(OrchestrationStatus.FAILED)
                    break

                state.begin_iteration(self.limits.max_model_iterations)
                remaining_tokens = self.limits.max_tokens - state.token_usage
                request = ModelRequest(
                    messages=tuple(state.messages),
                    max_tokens=min(max_tokens, remaining_tokens),
                    temperature=float(temperature),
                    metadata={
                        "trace_id": context.trace_id,
                        "session_id": context.session_id,
                        "task_id": context.task_id,
                        "iteration": state.iteration,
                    },
                    tools=offered_tools,
                )
                response = self.router.generate(
                    request,
                    preferred_model=preferred_model,
                    local_only=local_only,
                    min_context_tokens=min_context_tokens,
                )
                if not isinstance(response, ModelResponse):
                    raise TypeError("Router must return a ModelResponse.")

                input_used = (
                    response.input_tokens
                    if response.input_tokens is not None
                    else _estimate_message_tokens(state.messages)
                )
                output_used = (
                    response.output_tokens
                    if response.output_tokens is not None
                    else _estimate_tokens({
                        "text": response.text,
                        "tool_calls": [
                            call.to_dict() for call in response.tool_calls
                        ],
                    })
                )
                used_tokens = input_used + output_used
                state.add_token_usage(used_tokens)
                state.trace.append(
                    "model_response_received",
                    iteration=state.iteration,
                    payload={
                        "model_id": response.model_id,
                        "provider": response.provider,
                        "tool_call_count": len(response.tool_calls),
                        "tokens_used": used_tokens,
                    },
                )

                if state.token_usage > self.limits.max_tokens:
                    state.final_response = response
                    state.transition_to(OrchestrationStatus.FAILED)
                    break

                if not response.tool_calls:
                    state.final_response = response
                    state.messages.append(
                        {"role": "assistant", "content": response.text}
                    )
                    state.transition_to(OrchestrationStatus.SUCCEEDED)
                    break

                self._append_assistant_tool_calls(state, response)
                batch = self._execute_batch(
                    state,
                    tuple(response.tool_calls),
                    offered_tools,
                    context,
                    approval_id,
                )
                state.add_tool_batch(batch)
                self._append_tool_results(state, batch.outcomes)

                if state.status is not OrchestrationStatus.RUNNING:
                    break

                if batch.status.value == "succeeded":
                    continue

                if batch.status.value == "partial":
                    state.transition_to(
                        OrchestrationStatus.PARTIAL
                        if state.has_successful_tools
                        else OrchestrationStatus.FAILED
                    )
                    break

                if batch.status.value == "failed":
                    state.transition_to(
                        OrchestrationStatus.PARTIAL
                        if state.has_successful_tools
                        else OrchestrationStatus.FAILED
                    )
                    break

                if batch.status.value == "stopped":
                    if batch.stopped_reason in {
                        "execution_cancelled",
                        "deadline_exceeded",
                        "execution_context_inactive",
                    }:
                        state.transition_to(OrchestrationStatus.CANCELLED)
                    else:
                        state.transition_to(OrchestrationStatus.FAILED)
                    break

            except (ExecutionCancelled, DeadlineExceeded) as exc:
                state.trace.append(
                    "orchestration_cancelled",
                    iteration=state.iteration,
                    payload={"error": str(exc) or type(exc).__name__},
                )
                if state.status is OrchestrationStatus.RUNNING:
                    state.transition_to(OrchestrationStatus.CANCELLED)
                break
            except Exception as exc:
                state.trace.append(
                    "orchestration_failed",
                    iteration=state.iteration,
                    payload={
                        "error_type": type(exc).__name__,
                        "error": str(exc) or "orchestration failed",
                    },
                )
                if state.status is OrchestrationStatus.RUNNING:
                    state.transition_to(OrchestrationStatus.FAILED)
                break

        return state
