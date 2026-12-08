"""SQLite-backed execution journal."""

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import json
import sqlite3
from threading import RLock
from typing import Any

from .identity import ExecutionIdentity


import os
from pathlib import Path as _Path

def default_journal_path() -> str:
    explicit = os.getenv("SINDEN_JOURNAL_DB", "").strip()
    if explicit:
        return explicit
    data_dir = _Path(os.getenv("SINDEN_DATA_DIR", ".sinden-data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    return str(data_dir / "execution_journal.db")


class ExecutionState(str, Enum):
    CLAIMED = "claimed"
    AUTHORIZED_INTENT = "authorized_intent"
    DISPATCHED = "dispatched"
    EXECUTING = "executing"
    COMPLETED = "completed"
    OUTCOME_UNKNOWN = "outcome_unknown"
    RECONCILING = "reconciling"
    FAILED = "failed"
    DENIED = "denied"


_ALLOWED_TRANSITIONS = {
    ExecutionState.CLAIMED: {
        ExecutionState.AUTHORIZED_INTENT,
        ExecutionState.DENIED,
    },
    ExecutionState.AUTHORIZED_INTENT: {
        ExecutionState.DISPATCHED,
        ExecutionState.DENIED,
    },
    ExecutionState.DISPATCHED: {
        ExecutionState.EXECUTING,
        ExecutionState.OUTCOME_UNKNOWN,
    },
    ExecutionState.EXECUTING: {
        ExecutionState.COMPLETED,
        ExecutionState.OUTCOME_UNKNOWN,
    },
    ExecutionState.OUTCOME_UNKNOWN: {
        ExecutionState.RECONCILING,
    },
    ExecutionState.RECONCILING: {
        ExecutionState.COMPLETED,
        ExecutionState.FAILED,
        ExecutionState.DENIED,
    },
}


@dataclass(frozen=True)
class ExecutionJournalRecord:
    identity: ExecutionIdentity
    state: ExecutionState
    result: Any = None
    note: str | None = None
    created_at: str = ""
    updated_at: str = ""


class ExecutionIdentityConflict(ValueError):
    """An execution position belongs to a different identity."""


class InvalidExecutionTransition(ValueError):
    """A lifecycle transition is not permitted."""


class ExecutionJournal:
    """Transactional SQLite journal for tool execution."""

    def __init__(self, database_path: str):
        if not isinstance(database_path, str) or not database_path.strip():
            raise ValueError("database_path must be a non-empty string.")

        self._lock = RLock()
        self._connection = sqlite3.connect(
            database_path,
            timeout=30,
            isolation_level=None,
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row

        with self._lock:
            self._connection.execute("PRAGMA busy_timeout = 30000")
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=FULL")
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS execution_journal (
                    trace_id TEXT NOT NULL,
                    iteration INTEGER NOT NULL,
                    call_index INTEGER NOT NULL,
                    call_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    args_hash TEXT NOT NULL,
                    state TEXT NOT NULL,
                    result_json TEXT,
                    note TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (trace_id, iteration, call_index)
                )
            """)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _values(identity: ExecutionIdentity) -> tuple:
        if not isinstance(identity, ExecutionIdentity):
            raise TypeError("identity must be an ExecutionIdentity.")
        return (
            identity.trace_id,
            identity.iteration,
            identity.call_index,
            identity.call_id,
            identity.tool_name,
            identity.args_hash,
        )

    @staticmethod
    def _serialize_result(result: Any) -> str | None:
        if result is None:
            return None
        try:
            return json.dumps(
                result,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "result must contain JSON-compatible data."
            ) from exc

    @staticmethod
    def _from_row(row: sqlite3.Row) -> ExecutionJournalRecord:
        identity = ExecutionIdentity(
            trace_id=row["trace_id"],
            iteration=row["iteration"],
            call_index=row["call_index"],
            call_id=row["call_id"],
            tool_name=row["tool_name"],
            args_hash=row["args_hash"],
        )
        result = (
            json.loads(row["result_json"])
            if row["result_json"] is not None
            else None
        )
        return ExecutionJournalRecord(
            identity=identity,
            state=ExecutionState(row["state"]),
            result=result,
            note=row["note"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def claim(self, identity: ExecutionIdentity) -> ExecutionJournalRecord:
        """Claim an execution position exactly once."""
        values = self._values(identity)
        now = self._now()

        with self._lock:
            connection = self._connection
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute("""
                    INSERT OR IGNORE INTO execution_journal (
                        trace_id, iteration, call_index,
                        call_id, tool_name, args_hash,
                        state, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    *values,
                    ExecutionState.CLAIMED.value,
                    now,
                    now,
                ))

                row = connection.execute("""
                    SELECT * FROM execution_journal
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                """, values[:3]).fetchone()

                if row is None:
                    raise RuntimeError("Journal claim could not be retrieved.")

                record = self._from_row(row)
                if record.identity != identity:
                    raise ExecutionIdentityConflict(
                        "Execution position belongs to a different identity."
                    )

                connection.commit()
                return record
            except Exception:
                connection.rollback()
                raise

    def claim_once(
        self,
        identity: ExecutionIdentity,
    ) -> tuple[ExecutionJournalRecord, bool]:
        """Atomically create a claim and report whether this caller won."""
        values = self._values(identity)
        now = self._now()

        with self._lock:
            connection = self._connection
            connection.execute("BEGIN IMMEDIATE")

            try:
                cursor = connection.execute("""
                    INSERT OR IGNORE INTO execution_journal (
                        trace_id, iteration, call_index,
                        call_id, tool_name, args_hash,
                        state, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    *values,
                    ExecutionState.CLAIMED.value,
                    now,
                    now,
                ))

                created = cursor.rowcount == 1

                row = connection.execute("""
                    SELECT * FROM execution_journal
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                """, values[:3]).fetchone()

                if row is None:
                    raise RuntimeError(
                        "Journal claim could not be retrieved."
                    )

                record = self._from_row(row)

                if record.identity != identity:
                    raise ExecutionIdentityConflict(
                        "Execution position belongs to a different identity."
                    )

                connection.commit()
                return record, created

            except Exception:
                connection.rollback()
                raise

    def get(
        self, identity: ExecutionIdentity
    ) -> ExecutionJournalRecord | None:
        values = self._values(identity)

        with self._lock:
            row = self._connection.execute("""
                SELECT * FROM execution_journal
                WHERE trace_id = ? AND iteration = ? AND call_index = ?
            """, values[:3]).fetchone()

        if row is None:
            return None

        record = self._from_row(row)
        if record.identity != identity:
            raise ExecutionIdentityConflict(
                "Requested identity does not match journal record."
            )
        return record

    def transition(
        self,
        identity: ExecutionIdentity,
        target: ExecutionState,
        *,
        result: Any = None,
        note: str | None = None,
    ) -> ExecutionJournalRecord:
        """Validate and atomically persist one lifecycle transition."""
        values = self._values(identity)

        if not isinstance(target, ExecutionState):
            raise TypeError("target must be an ExecutionState.")
        if note is not None and not isinstance(note, str):
            raise TypeError("note must be a string or None.")

        result_json = self._serialize_result(result)
        now = self._now()

        with self._lock:
            connection = self._connection
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute("""
                    SELECT * FROM execution_journal
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                """, values[:3]).fetchone()

                if row is None:
                    raise KeyError("Execution identity has not been claimed.")

                current = self._from_row(row)
                if current.identity != identity:
                    raise ExecutionIdentityConflict(
                        "Execution identity does not match journal record."
                    )

                allowed = _ALLOWED_TRANSITIONS.get(current.state, set())
                if target not in allowed:
                    raise InvalidExecutionTransition(
                        f"Transition {current.state.value} -> "
                        f"{target.value} is not permitted."
                    )

                connection.execute("""
                    UPDATE execution_journal
                    SET state = ?, result_json = ?, note = ?, updated_at = ?
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                """, (
                    target.value,
                    result_json,
                    note,
                    now,
                    *values[:3],
                ))

                updated = connection.execute("""
                    SELECT * FROM execution_journal
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                """, values[:3]).fetchone()

                connection.commit()
                return self._from_row(updated)
            except Exception:
                connection.rollback()
                raise

    def list_non_terminal(
        self,
        *,
        trace_id: str | None = None,
    ) -> tuple[ExecutionJournalRecord, ...]:
        """Return pending executions without modifying their state."""
        if trace_id is not None:
            if not isinstance(trace_id, str) or not trace_id.strip():
                raise ValueError("trace_id must be a non-empty string.")

        query = """
            SELECT * FROM execution_journal
            WHERE state NOT IN (?, ?, ?)
        """
        params: list[Any] = [
            ExecutionState.COMPLETED.value,
            ExecutionState.FAILED.value,
            ExecutionState.DENIED.value,
        ]

        if trace_id is not None:
            query += " AND trace_id = ?"
            params.append(trace_id)

        query += """
            ORDER BY created_at, trace_id, iteration, call_index
        """

        with self._lock:
            rows = self._connection.execute(query, params).fetchall()

        return tuple(self._from_row(row) for row in rows)

    def __enter__(self):
        return self

    def pending_outcome_unknown(
        self, trace_id: str | None = None,
    ) -> tuple[ExecutionJournalRecord, ...]:
        query = "SELECT * FROM execution_journal WHERE state = ? "
        params: list = [ExecutionState.OUTCOME_UNKNOWN.value]
        if trace_id is not None:
            if not isinstance(trace_id, str) or not trace_id.strip():
                raise ValueError("trace_id must be a non-empty string.")
            query += " AND trace_id = ?"
            params.append(trace_id)
        query += " ORDER BY created_at, trace_id, iteration, call_index"
        with self._connection:
            rows = self._connection.execute(query, params).fetchall()
        return tuple(self._from_row(r) for r in rows)

    def close(self) -> None:
        self._connection.close()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
