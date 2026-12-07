from copy import deepcopy
from datetime import datetime, timezone
from threading import RLock
from typing import Any
from uuid import uuid4


class AuditLogger:
    """Thread-safe in-memory security audit log."""

    def __init__(self):
        self._events: list[dict[str, Any]] = []
        self._lock = RLock()

    def record(self, event_type: str, **fields: Any) -> dict[str, Any]:
        if not isinstance(event_type, str) or not event_type.strip():
            raise ValueError("Audit event is required.")

        reserved = {"event_id", "event", "timestamp"}
        collisions = reserved.intersection(fields)
        if collisions:
            raise ValueError(
                f"Reserved audit fields cannot be overridden: {sorted(collisions)}"
            )

        entry = {
            **deepcopy(fields),
            "event_id": str(uuid4()),
            "event": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        with self._lock:
            self._events.append(entry)
        return deepcopy(entry)

    def list_events(self) -> list[dict[str, Any]]:
        with self._lock:
            return deepcopy(self._events)
