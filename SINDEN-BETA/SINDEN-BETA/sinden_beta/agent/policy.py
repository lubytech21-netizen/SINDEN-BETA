from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass(frozen=True)
class AgentPolicy:
    """Capability-based authorization for SINDEN autonomous agents."""

    max_plan_steps: int = 32

    allowed_tools: tuple[str, ...] = (
        "retrieve_context",
        "summarize_context",
        "workspace_read",
        "workspace_write",
        "workspace_execute",
        "infrastructure_inspect",
        "security_audit",
    )

    require_approval_for_external_actions: bool = True
    require_approval_for_destructive_actions: bool = True

    allow_shell: bool = False
    allow_unrestricted_network: bool = False

    authorized_workspaces: tuple[str, ...] = ()
    authorized_targets: tuple[str, ...] = ()

    owner_id: str = "owner"
    audit_required: bool = True

    def validate_tool(self, tool_name: str) -> None:
        if tool_name not in self.allowed_tools:
            raise PermissionError(
                f"Tool '{tool_name}' is not allowlisted."
            )

    def validate_workspace(self, workspace: str) -> None:
        if workspace not in self.authorized_workspaces:
            raise PermissionError("Workspace is not authorized.")

    def validate_target(self, target: str) -> None:
        if target not in self.authorized_targets:
            raise PermissionError("Target is not authorized.")

    def validate_approval(
        self,
        approved: bool,
        approver_id: str | None,
        expires_at: datetime | None = None,
    ) -> None:
        if not approved:
            raise PermissionError("Explicit approval is required.")

        if approver_id != self.owner_id:
            raise PermissionError("Approval must come from the owner.")

        if expires_at is not None:
            if expires_at.tzinfo is None:
                raise ValueError("Approval expiry must be timezone-aware.")

            if expires_at <= datetime.now(timezone.utc):
                raise PermissionError("Approval has expired.")
