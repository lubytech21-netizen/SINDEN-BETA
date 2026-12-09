from copy import deepcopy
from time import monotonic
from uuid import uuid4

from sinden.security import AuditLogger, SecurityGate
from sinden.security.approval import payload_digest
from sinden.security.scope import ExecutionScope

from .registry import ToolRegistry
from .result import ToolExecutionResult
from .lifecycle import ToolExecutionLifecycle


class ToolExecutor:
    """Executes registered tools only after centralized security approval."""

    def __init__(
        self,
        registry: ToolRegistry,
        security_gate: SecurityGate,
        audit: AuditLogger | None = None,
    ):
        self.registry = registry
        self.security_gate = security_gate
        self.audit = audit or security_gate.audit

        if self.audit is not security_gate.audit:
            raise ValueError("Executor and SecurityGate must share one AuditLogger.")

        if security_gate.authority.audit is not self.audit:
            raise ValueError("OwnerAuthority must share the Executor AuditLogger.")

    def _record(self, event: str, **fields):
        if not self.security_gate.policy.audit_required:
            return None
        return self.audit.record(event, **fields)

    def _failure(
        self,
        task_id: str,
        tool_name: str,
        status: str,
        error: str,
        audit_id: str | None = None,
    ):
        return ToolExecutionResult(
            task_id=task_id,
            tool_name=tool_name,
            status=status,
            error=error,
            audit_id=audit_id,
        )

    def execute(
        self,
        *,
        requester_id: str,
        tool_name: str,
        payload: dict,
        scope: ExecutionScope,
        approval_id: str | None = None,
        agent_id: str | None = None,
        lifecycle: ToolExecutionLifecycle | None = None,
    ) -> ToolExecutionResult:
        task_id = str(uuid4())

        if lifecycle is not None and not isinstance(
            lifecycle, ToolExecutionLifecycle
        ):
            raise TypeError("lifecycle must implement ToolExecutionLifecycle.")

        if not isinstance(tool_name, str) or not tool_name.strip():
            reason = "Tool name is required."
            if lifecycle is not None:
                lifecycle.mark_denied(reason)
            return self._failure(
                task_id, str(tool_name), "denied", reason
            )

        try:
            payload_snapshot = deepcopy(payload)
            spec = self.registry.get(tool_name)
            spec.validate_payload(payload_snapshot)
            digest = payload_digest(payload_snapshot)

        except (KeyError, TypeError, ValueError) as exc:
            entry = self._record(
                "tool_execution_rejected",
                task_id=task_id,
                tool_name=tool_name,
                reason=str(exc),
            )
            if lifecycle is not None:
                lifecycle.mark_denied(str(exc))
            return self._failure(
                task_id,
                tool_name,
                "denied",
                str(exc),
                entry["event_id"] if entry else None,
            )

        decision = self.security_gate.check(
            requester_id=requester_id,
            tool_name=spec.name,
            capability=spec.capability,
            scope=scope,
            payload=payload_snapshot,
            external=spec.external,
            destructive=spec.destructive,
            requires_shell=spec.requires_shell,
            requires_network=spec.requires_network,
            approval_id=approval_id,
            agent_id=agent_id,
        )

        if not decision.allowed:
            entry = self._record(
                "tool_execution_denied",
                task_id=task_id,
                requester_id=requester_id,
                agent_id=agent_id,
                tool_name=spec.name,
                payload_digest=digest,
                reason=decision.reason,
                security_audit_id=decision.audit_id,
            )
            if lifecycle is not None:
                lifecycle.mark_denied(decision.reason)
            return self._failure(
                task_id,
                spec.name,
                "denied",
                decision.reason,
                entry["event_id"] if entry else decision.audit_id,
            )

        if decision.execution_payload is None:
            reason = "SecurityGate did not provide an execution payload."
            if lifecycle is not None:
                lifecycle.mark_denied(reason)
            return self._failure(
                task_id,
                spec.name,
                "denied",
                reason,
                decision.audit_id,
            )

        if lifecycle is not None:
            try:
                lifecycle.mark_authorized()
                lifecycle.mark_dispatched()
                lifecycle.mark_executing()
            except Exception as exc:
                try:
                    lifecycle.mark_uncertain(
                        "Lifecycle transition failed before handler: "
                        f"{type(exc).__name__}: {exc}"
                    )
                except Exception:
                    pass

                return self._failure(
                    task_id,
                    spec.name,
                    "failed",
                    f"Execution lifecycle failed: {type(exc).__name__}: {exc}",
                    decision.audit_id,
                )

        started = monotonic()
        start_entry = self._record(
            "tool_execution_started",
            task_id=task_id,
            requester_id=requester_id,
            agent_id=agent_id,
            tool_name=spec.name,
            capability=spec.capability,
            scope=scope.name,
            payload_digest=digest,
            security_audit_id=decision.audit_id,
        )

        try:
            output = spec.handler(deepcopy(decision.execution_payload))
        except Exception as exc:
            duration_ms = round((monotonic() - started) * 1000, 3)

            if lifecycle is not None:
                try:
                    lifecycle.mark_uncertain(
                        f"{type(exc).__name__}: {exc}"
                    )
                except Exception:
                    pass

            entry = self._record(
                "tool_execution_failed",
                task_id=task_id,
                requester_id=requester_id,
                agent_id=agent_id,
                tool_name=spec.name,
                duration_ms=duration_ms,
                error_type=type(exc).__name__,
                security_audit_id=decision.audit_id,
            )
            return self._failure(
                task_id,
                spec.name,
                "failed",
                f"{type(exc).__name__}: {exc}",
                entry["event_id"] if entry else decision.audit_id,
            )

        duration_ms = round((monotonic() - started) * 1000, 3)

        if lifecycle is not None:
            try:
                lifecycle.mark_completed(output)
            except Exception as exc:
                try:
                    lifecycle.mark_uncertain(
                        "Completion journal failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                except Exception:
                    pass

                entry = self._record(
                    "tool_execution_failed",
                    task_id=task_id,
                    requester_id=requester_id,
                    agent_id=agent_id,
                    tool_name=spec.name,
                    duration_ms=duration_ms,
                    error_type="LifecycleCompletionError",
                    security_audit_id=decision.audit_id,
                )
                return self._failure(
                    task_id,
                    spec.name,
                    "failed",
                    "Handler returned, but journal finalization failed: "
                    f"{type(exc).__name__}: {exc}",
                    entry["event_id"] if entry else decision.audit_id,
                )

        entry = self._record(
            "tool_execution_completed",
            task_id=task_id,
            requester_id=requester_id,
            agent_id=agent_id,
            tool_name=spec.name,
            duration_ms=duration_ms,
            security_audit_id=decision.audit_id,
        )

        return ToolExecutionResult(
            task_id=task_id,
            tool_name=spec.name,
            status="completed",
            output=output,
            audit_id=(
                entry["event_id"] if entry
                else start_entry["event_id"] if start_entry
                else decision.audit_id
            ),
        )
