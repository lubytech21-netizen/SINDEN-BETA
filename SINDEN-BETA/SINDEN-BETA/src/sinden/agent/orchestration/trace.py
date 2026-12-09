"""Append-only execution trace for SINDEN orchestration."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import isfinite
from threading import RLock
from types import MappingProxyType
from typing import Any
from uuid import uuid4


def _freeze(value: Any) -> Any:
    """Recursively freeze JSON-compatible values."""
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Trace payload keys must be strings.")
        return MappingProxyType({
            key: _freeze(item)
            for key, item in value.items()
        })

    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float) and isfinite(value):
        return value

    raise ValueError(
        f"Unsupported trace payload value: {type(value).__name__}"
    )


def _thaw(value: Any) -> Any:
    """Return ordinary JSON-compatible containers."""
    if isinstance(value, Mapping):
        return {
            key: _thaw(item)
            for key, item in value.items()
        }

    if isinstance(value, tuple):
        return [_thaw(item) for item in value]

    return value


@dataclass(frozen=True)
class TraceEvent:
    """One immutable event in an orchestration trace."""

    sequence: int
    kind: str
    iteration: int
    payload: Mapping[str, Any]
    event_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def __post_init__(self) -> None:
        if (
            isinstance(self.sequence, bool)
            or not isinstance(self.sequence, int)
            or self.sequence < 1
        ):
            raise ValueError("sequence must be a positive integer.")

        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("kind must be a non-empty string.")

        if (
            isinstance(self.iteration, bool)
            or not isinstance(self.iteration, int)
            or self.iteration < 0
        ):
            raise ValueError("iteration must be a non-negative integer.")

        if not isinstance(self.payload, Mapping):
            raise TypeError("payload must be a mapping.")

        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise ValueError("event_id must be a non-empty string.")

        if (
            not isinstance(self.timestamp, datetime)
            or self.timestamp.tzinfo is None
            or self.timestamp.utcoffset() is None
        ):
            raise ValueError("timestamp must be timezone-aware.")

        object.__setattr__(self, "payload", _freeze(self.payload))

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "event_id": self.event_id,
            "kind": self.kind,
            "iteration": self.iteration,
            "timestamp": self.timestamp.isoformat(),
            "payload": _thaw(self.payload),
        }


class ExecutionTrace:
    """Thread-safe append-only trace for one orchestration run."""

    def __init__(
        self,
        trace_id: str,
        *,
        session_id: str | None = None,
    ) -> None:
        if not isinstance(trace_id, str) or not trace_id.strip():
            raise ValueError("trace_id must be a non-empty string.")

        if session_id is not None and (
            not isinstance(session_id, str) or not session_id.strip()
        ):
            raise ValueError("session_id must be a non-empty string or None.")

        self.trace_id = trace_id
        self.session_id = session_id
        self._events: list[TraceEvent] = []
        self._lock = RLock()

    def append(
        self,
        kind: str,
        *,
        iteration: int = 0,
        payload: Mapping[str, Any] | None = None,
    ) -> TraceEvent:
        """Append one event and return its immutable representation."""
        if payload is None:
            payload = {}

        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping.")

        with self._lock:
            event = TraceEvent(
                sequence=len(self._events) + 1,
                kind=kind,
                iteration=iteration,
                payload=payload,
            )
            self._events.append(event)
            return event

    @property
    def events(self) -> tuple[TraceEvent, ...]:
        with self._lock:
            return tuple(self._events)

    @property
    def event_count(self) -> int:
        with self._lock:
            return len(self._events)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            events = tuple(self._events)

        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "event_count": len(events),
            "events": [event.to_dict() for event in events],
        }
