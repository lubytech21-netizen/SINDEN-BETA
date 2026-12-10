"""Internal lifecycle protocol for trusted tool execution."""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ToolExecutionLifecycle(Protocol):
    """Trusted callbacks around the side-effect boundary."""

    def mark_authorized(self) -> Any:
        ...

    def mark_dispatched(self) -> Any:
        ...

    def mark_executing(self) -> Any:
        ...

    def mark_completed(self, result: Any = None) -> Any:
        ...

    def mark_denied(self, note: str) -> Any:
        ...

    def mark_uncertain(self, note: str) -> Any:
        ...
