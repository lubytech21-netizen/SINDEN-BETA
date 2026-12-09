"""Thread-safe, session-scoped working memory."""

from copy import deepcopy
from threading import RLock
from typing import Any


class WorkingMemory:
    def __init__(self) -> None:
        self._sessions: dict[str, dict[str, Any]] = {}
        self._lock = RLock()

    @staticmethod
    def _validate_session(session_id: str) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")

    def set(self, session_id: str, key: str, value: Any) -> None:
        self._validate_session(session_id)
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string.")
        with self._lock:
            self._sessions.setdefault(session_id, {})[key] = deepcopy(value)

    def get(self, session_id: str, key: str, default: Any = None) -> Any:
        self._validate_session(session_id)
        with self._lock:
            value = self._sessions.get(session_id, {}).get(key, default)
            return deepcopy(value)

    def delete(self, session_id: str, key: str) -> bool:
        self._validate_session(session_id)
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or key not in session:
                return False
            del session[key]
            return True

    def snapshot(self, session_id: str) -> dict[str, Any]:
        self._validate_session(session_id)
        with self._lock:
            return deepcopy(self._sessions.get(session_id, {}))

    def clear(self, session_id: str) -> None:
        self._validate_session(session_id)
        with self._lock:
            self._sessions.pop(session_id, None)
