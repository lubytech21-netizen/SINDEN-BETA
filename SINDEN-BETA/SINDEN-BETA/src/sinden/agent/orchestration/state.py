"""Mutable state owned by one orchestration driver."""

from dataclasses import dataclass, field
from typing import Any

from sinden.llm.interface import ModelResponse

from .protocol import (
    OrchestrationStatus,
    ToolBatchResult,
    ToolOutcome,
    ToolOutcomeStatus,
)
from .trace import ExecutionTrace


@dataclass
class OrchestrationState:
    """Runtime state for one model/tool orchestration session."""

    trace: ExecutionTrace
    messages: list[dict[str, Any]]
    status: OrchestrationStatus = OrchestrationStatus.RUNNING
    iteration: int = 0
    tool_call_count: int = 0
    replan_count: int = 0
    token_usage: int = 0
    tool_outcomes: list[ToolOutcome] = field(default_factory=list)
    final_response: ModelResponse | None = None
    pending_approval_id: str | None = None
    _ingested_batch_keys: set[tuple[str, int]] = field(
        default_factory=set, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.trace, ExecutionTrace):
            raise TypeError("trace must be an ExecutionTrace.")

        if not isinstance(self.messages, list):
            raise TypeError("messages must be a list.")

        if any(not isinstance(message, dict) for message in self.messages):
            raise TypeError("Every message must be a dictionary.")

        self.messages = [
            {key: value for key, value in message.items()}
            for message in self.messages
        ]

        if not isinstance(self.status, OrchestrationStatus):
            raise TypeError("status must be an OrchestrationStatus.")

        self._validate_counter("iteration", self.iteration)
        self._validate_counter("tool_call_count", self.tool_call_count)
        self._validate_counter("replan_count", self.replan_count)
        self._validate_counter("token_usage", self.token_usage)

        if any(
            not isinstance(outcome, ToolOutcome)
            for outcome in self.tool_outcomes
        ):
            raise TypeError("tool_outcomes must contain ToolOutcome values.")

        if (
            self.final_response is not None
            and not isinstance(self.final_response, ModelResponse)
        ):
            raise TypeError("final_response must be a ModelResponse or None.")

        if (
            self.pending_approval_id is not None
            and (
                not isinstance(self.pending_approval_id, str)
                or not self.pending_approval_id.strip()
            )
        ):
            raise ValueError(
                "pending_approval_id must be a non-empty string or None."
            )

    @staticmethod
    def _validate_counter(name: str, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")
        if value < 0:
            raise ValueError(f"{name} cannot be negative.")

    @property
    def has_successful_tools(self) -> bool:
        return any(
            outcome.status is ToolOutcomeStatus.COMPLETED
            for outcome in self.tool_outcomes
        )

    @property
    def has_failures(self) -> bool:
        return any(
            outcome.status in {
                ToolOutcomeStatus.DENIED,
                ToolOutcomeStatus.FAILED,
                ToolOutcomeStatus.OUTCOME_UNKNOWN,
            }
            for outcome in self.tool_outcomes
        )

    def add_tool_outcome(self, outcome: ToolOutcome) -> None:
        if self.status is not OrchestrationStatus.RUNNING:
            raise RuntimeError(
                "Cannot append tool outcomes to a non-running state."
            )

        if not isinstance(outcome, ToolOutcome):
            raise TypeError("outcome must be a ToolOutcome.")

        if any(item.call_id == outcome.call_id for item in self.tool_outcomes):
            raise ValueError("Duplicate tool call outcome ID.")

        self.tool_outcomes.append(outcome)

        if outcome.status is ToolOutcomeStatus.ESCALATED:
            self.status = OrchestrationStatus.WAITING_APPROVAL
        elif outcome.status is ToolOutcomeStatus.OUTCOME_UNKNOWN:
            self.status = OrchestrationStatus.OUTCOME_UNKNOWN

    def add_tool_batch(self, batch: ToolBatchResult) -> None:
        """Atomically ingest one complete tool batch into this state."""
        if self.status is not OrchestrationStatus.RUNNING:
            raise RuntimeError(
                "Cannot append tool batches to a non-running state."
            )

        if not isinstance(batch, ToolBatchResult):
            raise TypeError("batch must be a ToolBatchResult.")

        if batch.trace_id != self.trace.trace_id:
            raise ValueError("Tool batch trace_id does not match state trace.")

        if batch.iteration != self.iteration:
            raise ValueError(
                "Tool batch iteration does not match active state iteration."
            )

        batch_key = (batch.trace_id, batch.iteration)
        if batch_key in self._ingested_batch_keys:
            raise ValueError("Tool batch was already ingested.")

        existing_ids = {item.call_id for item in self.tool_outcomes}
        incoming_ids = [item.call_id for item in batch.outcomes]

        if any(call_id in existing_ids for call_id in incoming_ids):
            raise ValueError("Tool batch contains an already recorded call ID.")

        # Record trace before mutating the state.
        self.trace.append(
            "tool_batch_ingested",
            iteration=batch.iteration,
            payload={
                "status": batch.status.value,
                "outcome_count": len(batch.outcomes),
                "call_ids": incoming_ids,
            },
        )

        self.tool_outcomes.extend(batch.outcomes)
        self._ingested_batch_keys.add(batch_key)

        if batch.status.value == "outcome_unknown":
            self.status = OrchestrationStatus.OUTCOME_UNKNOWN
        elif batch.status.value == "waiting_approval":
            self.status = OrchestrationStatus.WAITING_APPROVAL

    def add_token_usage(self, amount: int) -> None:
        self._validate_counter("token amount", amount)
        if self.status is not OrchestrationStatus.RUNNING:
            raise RuntimeError("Cannot charge tokens to a non-running state.")
        self.token_usage += amount

    def to_checkpoint(self) -> dict[str, Any]:
        """Create a data-only checkpoint; never serialize permission tokens."""
        return {
            "trace_id": self.trace.trace_id,
            "session_id": self.trace.session_id,
            "status": self.status.value,
            "messages": [
                {key: value for key, value in message.items()}
                for message in self.messages
            ],
            "iteration": self.iteration,
            "tool_call_count": self.tool_call_count,
            "replan_count": self.replan_count,
            "token_usage": self.token_usage,
            "tool_outcomes": [
                outcome.to_dict() for outcome in self.tool_outcomes
            ],
            "pending_approval_id": self.pending_approval_id,
            "ingested_batch_keys": [
                {"trace_id": trace_id, "iteration": iteration}
                for trace_id, iteration in sorted(self._ingested_batch_keys)
            ],
        }

    _ALLOWED_TRANSITIONS = {
        OrchestrationStatus.RUNNING: {
            OrchestrationStatus.SUCCEEDED,
            OrchestrationStatus.PARTIAL,
            OrchestrationStatus.FAILED,
            OrchestrationStatus.CANCELLED,
            OrchestrationStatus.WAITING_APPROVAL,
            OrchestrationStatus.OUTCOME_UNKNOWN,
        },
        OrchestrationStatus.WAITING_APPROVAL: {
            OrchestrationStatus.RUNNING,
            OrchestrationStatus.CANCELLED,
            OrchestrationStatus.FAILED,
            OrchestrationStatus.OUTCOME_UNKNOWN,
        },
    }

    @property
    def is_terminal(self) -> bool:
        return self.status in {
            OrchestrationStatus.SUCCEEDED,
            OrchestrationStatus.PARTIAL,
            OrchestrationStatus.FAILED,
            OrchestrationStatus.CANCELLED,
            OrchestrationStatus.OUTCOME_UNKNOWN,
        }

    def transition_to(self, new_status: OrchestrationStatus) -> None:
        if not isinstance(new_status, OrchestrationStatus):
            raise TypeError("new_status must be an OrchestrationStatus.")

        allowed = self._ALLOWED_TRANSITIONS.get(self.status, set())
        if new_status not in allowed:
            raise RuntimeError(
                f"Invalid orchestration transition: "
                f"{self.status.value} -> {new_status.value}"
            )

        self.status = new_status

    def begin_iteration(self, max_iterations: int) -> int:
        self._validate_counter("max_iterations", max_iterations)
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        if self.status is not OrchestrationStatus.RUNNING:
            raise RuntimeError("Cannot begin an iteration unless running.")
        if self.iteration >= max_iterations:
            raise RuntimeError("Model iteration limit exceeded.")

        self.iteration += 1
        return self.iteration

    def record_tool_call(self, max_tool_calls: int) -> int:
        self._validate_counter("max_tool_calls", max_tool_calls)
        if self.status is not OrchestrationStatus.RUNNING:
            raise RuntimeError("Cannot record a tool call unless running.")
        if self.tool_call_count >= max_tool_calls:
            raise RuntimeError("Tool call limit exceeded.")

        self.tool_call_count += 1
        return self.tool_call_count

    def record_replan(self, max_replans: int) -> int:
        self._validate_counter("max_replans", max_replans)
        if self.status is not OrchestrationStatus.RUNNING:
            raise RuntimeError("Cannot re-plan unless running.")
        if self.replan_count >= max_replans:
            raise RuntimeError("Re-plan limit exceeded.")

        self.replan_count += 1
        return self.replan_count
