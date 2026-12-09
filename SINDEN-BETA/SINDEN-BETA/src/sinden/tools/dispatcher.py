"""Trusted dispatch boundary for model-proposed tool calls."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any

from sinden.llm.interface import ToolCall, ToolDefinition
from sinden.security.scope import ExecutionScope

from .executor import ToolExecutor
from .interface import ToolSpec
from .lifecycle import ToolExecutionLifecycle


@dataclass(frozen=True)
class ToolDispatchResult:
    """Result of dispatching one model-proposed tool call."""

    call_id: str
    tool_name: str
    status: str
    task_id: str | None = None
    output: Any = None
    error: str | None = None
    audit_id: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.status == "completed"


def _to_plain_json(value: Any) -> Any:
    """Convert immutable JSON containers into ordinary JSON data."""

    if isinstance(value, Mapping):
        return {
            key: _to_plain_json(item)
            for key, item in value.items()
        }

    if isinstance(value, (tuple, list)):
        return [_to_plain_json(item) for item in value]

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float) and isfinite(value):
        return value

    raise ValueError(
        f"Unsupported JSON value: {type(value).__name__}"
    )


def _public_definition(spec: ToolSpec) -> ToolDefinition:
    """Build the exact public definition from trusted registry metadata."""

    return ToolDefinition(
        name=spec.name,
        description=spec.description,
        input_schema=_to_plain_json(spec.input_schema),
    )


class ToolDispatcher:
    """Validate model tool calls and delegate execution to ToolExecutor.

    The dispatcher never invokes ToolSpec.handler directly.
    """

    def __init__(self, executor: ToolExecutor):
        if not isinstance(executor, ToolExecutor):
            raise TypeError("executor must be a ToolExecutor.")

        self.executor = executor
        self.registry = executor.registry
        self.audit = executor.audit

    def _reject(
        self,
        call: ToolCall,
        reason: str,
        *,
        lifecycle: ToolExecutionLifecycle | None = None,
    ) -> ToolDispatchResult:
        if lifecycle is not None:
            lifecycle.mark_denied(reason)

        audit_id = None

        if self.executor.security_gate.policy.audit_required:
            entry = self.audit.record(
                "tool_dispatch_rejected",
                call_id=call.id,
                tool_name=call.name,
                reason=reason,
            )
            audit_id = entry["event_id"]

        return ToolDispatchResult(
            call_id=call.id,
            tool_name=call.name,
            status="denied",
            error=reason,
            audit_id=audit_id,
        )

    def dispatch(
        self,
        call: ToolCall,
        *,
        offered_tools: tuple[ToolDefinition, ...],
        requester_id: str,
        scope: ExecutionScope,
        approval_id: str | None = None,
        agent_id: str | None = None,
        lifecycle: ToolExecutionLifecycle | None = None,
    ) -> ToolDispatchResult:
        """Dispatch one model-proposed call through the trusted executor."""

        if not isinstance(call, ToolCall):
            raise TypeError("call must be a ToolCall.")

        if lifecycle is not None and not isinstance(
            lifecycle, ToolExecutionLifecycle
        ):
            raise TypeError("lifecycle must implement ToolExecutionLifecycle.")

        if not isinstance(requester_id, str) or not requester_id.strip():
            raise ValueError("Trusted requester identity is required.")

        if not isinstance(scope, ExecutionScope):
            raise TypeError("scope must be an ExecutionScope.")

        if approval_id is not None and (
            not isinstance(approval_id, str) or not approval_id.strip()
        ):
            raise ValueError("approval_id must be a non-empty string.")

        offered = tuple(offered_tools)

        if any(
            not isinstance(item, ToolDefinition)
            for item in offered
        ):
            raise TypeError(
                "Every offered tool must be a ToolDefinition."
            )

        offered_by_name = {}

        for definition in offered:
            if definition.name in offered_by_name:
                return self._reject(
                    call,
                    "Duplicate offered tool definition.",
                    lifecycle=lifecycle,
                )

            offered_by_name[definition.name] = definition

        offered_definition = offered_by_name.get(call.name)

        if offered_definition is None:
            return self._reject(
                call,
                "Tool was not offered to the model.",
                lifecycle=lifecycle,
            )

        try:
            spec = self.registry.get(call.name)
        except KeyError:
            return self._reject(
                call,
                "Tool is not registered.",
                lifecycle=lifecycle,
            )

        try:
            registered_definition = _public_definition(spec)
        except (TypeError, ValueError) as exc:
            return self._reject(
                call,
                f"Registered tool definition is invalid: {exc}",
                lifecycle=lifecycle,
            )

        if offered_definition.to_dict() != registered_definition.to_dict():
            return self._reject(
                call,
                "Offered tool definition does not match the registry.",
                lifecycle=lifecycle,
            )

        try:
            payload = _to_plain_json(call.arguments)
        except (TypeError, ValueError) as exc:
            return self._reject(
                call,
                f"Tool arguments are invalid JSON: {exc}",
                lifecycle=lifecycle,
            )

        execution = self.executor.execute(
            requester_id=requester_id,
            tool_name=spec.name,
            payload=payload,
            scope=scope,
            approval_id=approval_id,
            agent_id=agent_id,
            lifecycle=lifecycle,
        )

        return ToolDispatchResult(
            call_id=call.id,
            tool_name=execution.tool_name,
            task_id=execution.task_id,
            status=execution.status,
            output=execution.output,
            error=execution.error,
            audit_id=execution.audit_id,
        )
