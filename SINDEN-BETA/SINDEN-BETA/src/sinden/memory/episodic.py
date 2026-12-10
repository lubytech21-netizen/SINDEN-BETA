"""Append-only episodic event memory."""

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import RLock
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class MemoryEvent:
    session_id: str
    kind: str
    payload: dict[str, Any]
    event_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class EpisodicMemory:
    """In-process event log. Persistence can be supplied by a future backend."""

    def __init__(self) -> None:
        self._events: list[MemoryEvent] = []
        self._lock = RLock()

    def append(
        self,
        session_id: str,
        kind: str,
        payload: dict[str, Any],
    ) -> MemoryEvent:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("kind must be a non-empty string.")
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dictionary.")

        event = MemoryEvent(
            session_id=session_id,
            kind=kind,
            payload=deepcopy(payload),
        )
        with self._lock:
            self._events.append(event)
        return event

    def list_events(
        self,
        session_id: str,
        *,
        kind: str | None = None,
        limit: int | None = None,
    ) -> list[MemoryEvent]:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")
        if limit is not None and limit < 0:
            raise ValueError("limit cannot be negative.")

        with self._lock:
            events = [
                event for event in self._events
                if event.session_id == session_id
                and (kind is None or event.kind == kind)
            ]
            if limit is not None:
                events = events[-limit:] if limit else []
            return deepcopy(events)

    def count(self, session_id: str | None = None) -> int:
        with self._lock:
            if session_id is None:
                return len(self._events)
            return sum(e.session_id == session_id for e in self._events)
