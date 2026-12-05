from dataclasses import dataclass
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Callable
from uuid import uuid4

from .authority import OwnerAuthority
from .policy import AgentPolicy


@dataclass(frozen=True)
class ExecutionResult:
    task_id: str
    status: str
    result: Any = None
    error: str | None = None


class AutonomousExecutor:
    """Capability-checked executor for registered agent tools."""

    def __init__(
        self,
        policy: AgentPolicy,
        authority: OwnerAuthority,
    ):
        self.policy = policy
        self.authority = authority
        self._tools: dict[str, tuple[str, Callable]] = {}
        self._audit: list[dict] = []
        self._lock = RLock()

    def register_tool(
        self,
        name: str,
        capability: str,
        handler: Callable,
    ) -> None:
        if not name or not capability or not callable(handler):
            raise ValueError("Invalid tool registration.")

        self.policy.validate_tool(name)

        with self._lock:
            if name in self._tools:
                raise ValueError(f"Tool already registered: {name}")

            self._tools[name] = (capability, handler)

    def execute(
        self,
        tool_name: str,
        payload: dict[str, Any],
        scope: str = "project",
    ) -> ExecutionResult:
        task_id = str(uuid4())

        with self._lock:
            tool = self._tools.get(tool_name)

        if tool is None:
            return self._finish(
                task_id, "denied", error="Tool is not registered."
            )

        capability, handler = tool

        try:
            self.policy.validate_tool(tool_name)

            if not self.authority.authorize(capability, scope):
                return self._finish(
                    task_id,
                    "denied",
                    error="Owner authorization is missing or expired.",
                )

            result = handler(payload)

            return self._finish(
                task_id,
                "completed",
                result=result,
            )

        except Exception as exc:
            return self._finish(
                task_id,
                "failed",
                error=f"{type(exc).__name__}: {exc}",
            )

    def audit_log(self) -> list[dict]:
        with self._lock:
            return [dict(entry) for entry in self._audit]

    def _finish(
        self,
        task_id: str,
        status: str,
        result: Any = None,
        error: str | None = None,
    ) -> ExecutionResult:
        with self._lock:
            self._audit.append({
                "task_id": task_id,
                "status": status,
                "error": error,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

        return ExecutionResult(
            task_id=task_id,
            status=status,
            result=result,
            error=error,
        )
