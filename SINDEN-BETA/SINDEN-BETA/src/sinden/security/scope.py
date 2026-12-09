from copy import deepcopy
from dataclasses import dataclass

from .policy import SecurityPolicy


@dataclass(frozen=True)
class ExecutionScope:
    name: str
    workspace: str | None = None
    target: str | None = None


class ScopeGuard:
    FILESYSTEM_TOOLS = {
        "workspace_read",
        "workspace_write",
        "workspace_execute",
    }

    def __init__(self, policy: SecurityPolicy):
        self.policy = policy

    def validate(self, scope: ExecutionScope):
        if not isinstance(scope, ExecutionScope):
            raise TypeError("scope must be an ExecutionScope.")

        if not isinstance(scope.name, str) or not scope.name.strip():
            raise PermissionError("Execution scope is required.")

        workspace = None
        if scope.workspace is not None:
            workspace = str(self.policy.validate_workspace(scope.workspace))

        if scope.target is not None:
            self.policy.validate_target(scope.target)

        return ExecutionScope(
            name=scope.name,
            workspace=workspace,
            target=scope.target,
        )

    def normalize_payload(
        self,
        scope: ExecutionScope,
        tool_name: str,
        payload: dict,
    ) -> dict:
        if not isinstance(payload, dict):
            raise TypeError("Tool payload must be an object.")

        normalized = deepcopy(payload)

        if tool_name not in self.FILESYSTEM_TOOLS:
            return normalized

        if scope.workspace is None:
            raise PermissionError(
                "Filesystem tools require an authorized workspace."
            )

        if tool_name in {"workspace_read", "workspace_write"}:
            if "path" not in normalized:
                raise PermissionError(
                    "Filesystem read/write requires a resource path."
                )

        if "path" in normalized:
            normalized["path"] = str(
                self.policy.validate_resource_path(
                    scope.workspace,
                    normalized["path"],
                )
            )

        return normalized
