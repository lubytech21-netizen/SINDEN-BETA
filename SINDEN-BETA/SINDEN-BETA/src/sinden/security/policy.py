from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class SecurityPolicy:
    owner_id: str = "owner"

    allowed_tools: tuple[str, ...] = (
        "retrieve_context",
        "summarize_context",
        "workspace_read",
        "workspace_write",
        "workspace_execute",
        "infrastructure_inspect",
        "security_audit",
    )

    authorized_workspaces: tuple[str, ...] = ()
    authorized_targets: tuple[str, ...] = ()

    require_approval_for_external_actions: bool = True
    require_approval_for_destructive_actions: bool = True

    allow_shell: bool = False
    allow_unrestricted_network: bool = False
    audit_required: bool = True

    def __post_init__(self):
        if not isinstance(self.owner_id, str) or not self.owner_id.strip():
            raise ValueError("Owner ID is required.")
        object.__setattr__(self, "owner_id", self.owner_id.strip())

        collection_fields = (
            "allowed_tools",
            "authorized_workspaces",
            "authorized_targets",
        )

        for field_name in collection_fields:
            values = getattr(self, field_name)

            if not isinstance(values, (tuple, list)):
                raise ValueError(
                    f"{field_name} must be a tuple or list of strings."
                )

            normalized = tuple(
                value.strip() if isinstance(value, str) else value
                for value in values
            )

            if any(
                not isinstance(value, str) or not value
                for value in normalized
            ):
                raise ValueError(
                    f"{field_name} must contain non-empty strings."
                )

            object.__setattr__(self, field_name, normalized)

        boolean_fields = (
            "require_approval_for_external_actions",
            "require_approval_for_destructive_actions",
            "allow_shell",
            "allow_unrestricted_network",
            "audit_required",
        )

        for field_name in boolean_fields:
            if not isinstance(getattr(self, field_name), bool):
                raise ValueError(f"{field_name} must be boolean.")

    def validate_tool(
        self,
        tool_name: str,
        *,
        requires_shell: bool = False,
        requires_network: bool = False,
    ):
        if tool_name not in self.allowed_tools:
            raise PermissionError(f"Tool '{tool_name}' is not allowlisted.")
        if requires_shell and not self.allow_shell:
            raise PermissionError("Shell execution is disabled by policy.")
        if requires_network and not self.allow_unrestricted_network:
            raise PermissionError("Unrestricted network access is disabled.")

    def validate_workspace(self, workspace: str) -> Path:
        if not isinstance(workspace, str) or not workspace.strip():
            raise PermissionError("Workspace is required.")

        try:
            candidate = Path(workspace).expanduser().resolve(strict=True)
            if not candidate.is_dir():
                raise PermissionError("Workspace must be an existing directory.")

            roots = [
                Path(root).expanduser().resolve(strict=True)
                for root in self.authorized_workspaces
            ]
        except (OSError, RuntimeError) as exc:
            raise PermissionError("Workspace cannot be resolved.") from exc

        if not any(
            candidate == authorized
            or candidate.is_relative_to(authorized)
            for authorized in roots
        ):
            raise PermissionError("Workspace is outside authorized roots.")

        return candidate

    def validate_resource_path(
        self,
        workspace: str,
        resource_path: str,
    ) -> Path:
        if not isinstance(resource_path, str) or not resource_path.strip():
            raise PermissionError("Resource path is required.")

        if "\x00" in resource_path:
            raise PermissionError("Resource path contains a null byte.")

        root = self.validate_workspace(workspace)
        raw_path = Path(resource_path).expanduser()

        if ".." in raw_path.parts:
            raise PermissionError("Path traversal is not allowed.")

        try:
            unresolved = (
                raw_path if raw_path.is_absolute() else root / raw_path
            )
            # Normalize path syntax without following symlinks.
            candidate = Path(os.path.abspath(unresolved))
        except (OSError, RuntimeError, ValueError) as exc:
            raise PermissionError("Resource path cannot be normalized.") from exc

        if candidate != root and not candidate.is_relative_to(root):
            raise PermissionError(
                "Resource path is outside authorized workspace."
            )

        return candidate

    def validate_target(self, target: str):
        if (
            not isinstance(target, str)
            or not target
            or target not in self.authorized_targets
        ):
            raise PermissionError("Target is not authorized.")

    def approval_required(self, *, external=False, destructive=False):
        return (
            (external and self.require_approval_for_external_actions)
            or (destructive and self.require_approval_for_destructive_actions)
        )
