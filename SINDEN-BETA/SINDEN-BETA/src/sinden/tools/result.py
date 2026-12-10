from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolExecutionResult:
    task_id: str
    tool_name: str
    status: str
    output: Any = None
    error: str | None = None
    audit_id: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.status == "completed"
