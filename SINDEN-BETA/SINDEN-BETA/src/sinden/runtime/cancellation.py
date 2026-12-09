"""Thread-safe cancellation primitives for SINDEN execution."""

from threading import Event, Lock


class ExecutionCancelled(RuntimeError):
    """Raised when an execution has been cancelled."""


class CancellationToken:
    """A one-way, thread-safe cancellation signal."""

    def __init__(self) -> None:
        self._event = Event()
        self._lock = Lock()
        self._reason: str | None = None

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    def cancel(self, reason: str | None = None) -> bool:
        """Cancel once. Return False if cancellation already happened."""
        if reason is not None and not isinstance(reason, str):
            raise TypeError("Cancellation reason must be a string or None.")

        with self._lock:
            if self._event.is_set():
                return False

            self._reason = reason
            self._event.set()
            return True

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for cancellation; return whether cancellation occurred."""
        if timeout is not None:
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
                raise TypeError("timeout must be a number or None.")
            if timeout < 0:
                raise ValueError("timeout cannot be negative.")

        return self._event.wait(timeout)

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            detail = self.reason or "Execution was cancelled."
            raise ExecutionCancelled(detail)
