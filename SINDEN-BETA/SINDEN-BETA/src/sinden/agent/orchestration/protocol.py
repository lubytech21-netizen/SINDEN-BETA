"""Contracts between orchestration and the security execution pipeline."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from types import MappingProxyType
from typing import Any, Protocol

from sinden.llm.interface import ToolCall, ToolDefinition
from sinden.runtime import ExecutionContext


class OrchestrationStatus(str, Enum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"
    WAITING_APPROVAL = "waiting_approval"
    OUTCOME_UNKNOWN = "outcome_unknown"


class ToolOutcomeStatus(str, Enum):
    COMPLETED = "completed"
    DENIED = "denied"
    FAILED = "failed"
    ESCALATED = "escalated"
    OUTCOME_UNKNOWN = "outcome_unknown"
    SKIPPED = "skipped"


class ToolBatchStatus(str, Enum):
    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    FAILED = "failed"
    STOPPED = "stopped"
    WAITING_APPROVAL = "waiting_approval"
    OUTCOME_UNKNOWN = "outcome_unknown"


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Result mapping keys must be strings.")
        return MappingProxyType({
            key: _freeze(item) for key, item in value.items()
        })

    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float) and isfinite(value):
        return value

    raise ValueError(
        f"Unsupported result value: {type(value).__name__}"
    )


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


@dataclass(frozen=True)
class ToolOutcome:
    """Structured result of one security-pipeline invocation."""

    call_id: str
    tool_name: str
    status: ToolOutcomeStatus
    output: Any = None
    error: str | None = None
    reason_code: str | None = None
    audit_id: str | None = None
    call_index: int | None = None

    def __post_init__(self) -> None:
        for name in ("call_id", "tool_name"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")

        if not isinstance(self.status, ToolOutcomeStatus):
            raise TypeError("status must be a ToolOutcomeStatus.")

        if self.call_index is not None:
            if isinstance(self.call_index, bool) or not isinstance(
                self.call_index, int
            ):
                raise TypeError("call_index must be an integer or None.")
            if self.call_index < 0:
                raise ValueError("call_index cannot be negative.")

        for name in ("error", "reason_code", "audit_id"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{name} must be a string or None.")

        object.__setattr__(self, "output", _freeze(self.output))

        if self.status is ToolOutcomeStatus.COMPLETED:
            if self.error is not None or self.reason_code is not None:
                raise ValueError(
                    "Completed outcomes cannot contain error or reason_code."
                )

        if self.status is ToolOutcomeStatus.DENIED and not self.reason_code:
            raise ValueError("Denied outcomes require a reason_code.")

        if self.status is ToolOutcomeStatus.OUTCOME_UNKNOWN:
            if not self.error:
                raise ValueError(
                    "Outcome-unknown results require an explanatory error."
                )

        if self.status is ToolOutcomeStatus.SKIPPED:
            if not self.reason_code:
                raise ValueError("Skipped outcomes require a reason_code.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "status": self.status.value,
            "output": _thaw(self.output),
            "error": self.error,
            "reason_code": self.reason_code,
            "audit_id": self.audit_id,
            "call_index": self.call_index,
        }


@dataclass(frozen=True)
class ToolBatchResult:
    """Immutable result of one sequential model tool-call batch."""

    trace_id: str
    iteration: int
    outcomes: tuple[ToolOutcome, ...]
    stopped_reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.trace_id, str) or not self.trace_id.strip():
            raise ValueError("trace_id must be a non-empty string.")

        if (
            isinstance(self.iteration, bool)
            or not isinstance(self.iteration, int)
            or self.iteration < 0
        ):
            raise ValueError("iteration must be a non-negative integer.")

        outcomes = tuple(self.outcomes)

        if not outcomes:
            raise ValueError("A tool batch must contain at least one outcome.")

        if any(not isinstance(item, ToolOutcome) for item in outcomes):
            raise TypeError("outcomes must contain ToolOutcome values.")

        indices = [item.call_index for item in outcomes]
        if indices != list(range(len(outcomes))):
            raise ValueError(
                "Batch outcomes must have contiguous call_index values "
                "starting at zero and preserve original call order."
            )

        call_ids = [item.call_id for item in outcomes]
        if len(call_ids) != len(set(call_ids)):
            raise ValueError("Batch outcomes contain duplicate call IDs.")

        if self.stopped_reason is not None:
            if (
                not isinstance(self.stopped_reason, str)
                or not self.stopped_reason.strip()
            ):
                raise ValueError(
                    "stopped_reason must be a non-empty string or None."
                )

        if (
            any(item.status is ToolOutcomeStatus.SKIPPED for item in outcomes)
            and self.stopped_reason is None
        ):
            raise ValueError(
                "A batch containing skipped calls requires stopped_reason."
            )

        object.__setattr__(self, "outcomes", outcomes)

    @property
    def status(self) -> ToolBatchStatus:
        statuses = [item.status for item in self.outcomes]

        if ToolOutcomeStatus.OUTCOME_UNKNOWN in statuses:
            return ToolBatchStatus.OUTCOME_UNKNOWN

        if ToolOutcomeStatus.ESCALATED in statuses:
            return ToolBatchStatus.WAITING_APPROVAL

        if all(item is ToolOutcomeStatus.COMPLETED for item in statuses):
            return ToolBatchStatus.SUCCEEDED

        if ToolOutcomeStatus.COMPLETED in statuses:
            return ToolBatchStatus.PARTIAL

        if any(
            status in {
                ToolOutcomeStatus.DENIED,
                ToolOutcomeStatus.FAILED,
            }
            for status in statuses
        ):
            return ToolBatchStatus.FAILED

        if ToolOutcomeStatus.SKIPPED in statuses:
            return ToolBatchStatus.STOPPED

        return ToolBatchStatus.FAILED

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "iteration": self.iteration,
            "status": self.status.value,
            "stopped_reason": self.stopped_reason,
            "outcomes": [item.to_dict() for item in self.outcomes],
        }


class SecurityPipeline(Protocol):
    """Trusted boundary for executing exactly one proposed tool call."""

    def execute_once(
        self,
        call: ToolCall,
        *,
        offered_tools: tuple[ToolDefinition, ...],
        context: ExecutionContext,
        iteration: int,
        call_index: int,
        approval_id: str | None = None,
    ) -> ToolOutcome:
        """Validate, authorize and execute one call; never execute batches."""
        ...
