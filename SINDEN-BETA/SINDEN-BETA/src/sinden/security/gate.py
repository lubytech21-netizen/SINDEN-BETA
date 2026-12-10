from dataclasses import dataclass
from typing import Any

from .approval import ApprovalManager
from .audit import AuditLogger
from .authority import OwnerAuthority
from .policy import SecurityPolicy
from .scope import ExecutionScope, ScopeGuard


@dataclass(frozen=True)
class SecurityDecision:
    allowed: bool
    reason: str
    audit_id: str | None = None
    execution_payload: dict[str, Any] | None = None


class SecurityGate:
    """Central authorization gate. It never executes tools."""

    def __init__(
        self,
        policy: SecurityPolicy,
        authority: OwnerAuthority,
        approvals: ApprovalManager,
        audit: AuditLogger | None = None,
        agent_registry=None,
        require_internal_agent: bool = False,
    ):
        if not (
            policy.owner_id
            == authority.owner_id
            == approvals.owner_id
        ):
            raise ValueError(
                "Security components must share the same owner identity."
            )

        self.policy = policy
        self.authority = authority
        self.approvals = approvals
        self.audit = audit or AuditLogger()
        if not isinstance(require_internal_agent, bool):
            raise TypeError("require_internal_agent must be a bool.")

        if agent_registry is not None and not callable(
            getattr(agent_registry, "is_active", None)
        ):
            raise TypeError("agent_registry must provide is_active(agent_id).")

        if require_internal_agent and agent_registry is None:
            raise ValueError(
                "Internal agent enforcement requires an agent registry."
            )

        self.agent_registry = agent_registry
        self.require_internal_agent = require_internal_agent
        self.scope_guard = ScopeGuard(policy)

    def check(
        self,
        *,
        requester_id: str,
        tool_name: str,
        capability: str,
        scope: ExecutionScope,
        payload: dict[str, Any],
        external: bool = False,
        destructive: bool = False,
        requires_shell: bool = False,
        requires_network: bool = False,
        approval_id: str | None = None,
        agent_id: str | None = None,
    ) -> SecurityDecision:
        try:
            if not isinstance(requester_id, str) or not requester_id.strip():
                raise PermissionError("Requester identity is required.")

            if agent_id is not None and (
                not isinstance(agent_id, str) or not agent_id.strip()
            ):
                raise PermissionError("Agent identity is invalid.")

            if self.require_internal_agent and agent_id is None:
                raise PermissionError(
                    "An internal SINDEN agent identity is required."
                )

            if self.agent_registry is not None and agent_id is not None:
                if not self.agent_registry.is_active(agent_id):
                    raise PermissionError(
                        "Agent is not registered or is inactive."
                    )

            self.policy.validate_tool(
                tool_name,
                requires_shell=requires_shell,
                requires_network=requires_network,
            )

            normalized_scope = self.scope_guard.validate(scope)
            execution_payload = self.scope_guard.normalize_payload(
                normalized_scope,
                tool_name,
                payload,
            )

            if not self.authority.authorize(
                capability,
                normalized_scope.name,
            ):
                raise PermissionError(
                    "Owner authorization is missing or expired."
                )

            if self.policy.approval_required(
                external=external,
                destructive=destructive,
            ):
                if not approval_id:
                    raise PermissionError(
                        "Explicit owner approval is required."
                    )

                self.approvals.consume(
                    approval_id,
                    tool_name=tool_name,
                    capability=capability,
                    scope=normalized_scope.name,
                    workspace=normalized_scope.workspace,
                    payload=execution_payload,
                )

            entry = self.audit.record(
                "security_allowed",
                requester_id=requester_id,
                agent_id=agent_id,
                tool_name=tool_name,
                capability=capability,
                scope=normalized_scope.name,
            )

            return SecurityDecision(
                True,
                "authorized",
                entry["event_id"],
                execution_payload,
            )

        except (PermissionError, ValueError, TypeError) as exc:
            entry = self.audit.record(
                "security_denied",
                requester_id=requester_id,
                agent_id=agent_id,
                tool_name=tool_name,
                capability=capability,
                scope=getattr(scope, "name", None),
                reason=str(exc),
            )
            return SecurityDecision(
                False,
                str(exc),
                entry["event_id"],
            )
