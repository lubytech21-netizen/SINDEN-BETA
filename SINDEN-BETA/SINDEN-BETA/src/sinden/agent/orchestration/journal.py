"""SQLite-backed execution journal."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from math import isfinite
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
    REJECTED_AFTER_EFFECT = "rejected_after_effect"


_JOURNAL_UNSET = object()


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
    # Reconciliation state changes are only permitted through the
    # fenced reconciliation lease methods below.
    ExecutionState.OUTCOME_UNKNOWN: set(),
    ExecutionState.RECONCILING: set(),
}


@dataclass(frozen=True)
class ExecutionJournalRecord:
    identity: ExecutionIdentity
    state: ExecutionState
    result: Any = None
    note: str | None = None
    created_at: str = ""
    updated_at: str = ""
    lease_owner: str | None = None
    lease_expires_at: str | None = None
    lease_kind: str | None = None
    fence_token: int = 0
    attempts: int = 0
    side_effect_possible: bool = False
    authorization_grant_id: str | None = None
    started_at: str | None = None
    completed_at: str | None = None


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
                    lease_owner TEXT,
                    lease_expires_at TEXT,
                    lease_kind TEXT,
                    fence_token INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    side_effect_possible INTEGER NOT NULL DEFAULT 0,
                    authorization_grant_id TEXT,
                    started_at TEXT,
                    completed_at TEXT,
                    PRIMARY KEY (trace_id, iteration, call_index)
                )
            """)

            # Additive migration: preserve existing journal records.
            existing_columns = {
                row["name"]
                for row in self._connection.execute(
                    "PRAGMA table_info(execution_journal)"
                ).fetchall()
            }

            migrations = {
                "lease_owner": "TEXT",
                "lease_expires_at": "TEXT",
                "lease_kind": "TEXT",
                "fence_token": "INTEGER NOT NULL DEFAULT 0",
                "attempts": "INTEGER NOT NULL DEFAULT 0",
                "side_effect_possible": (
                    "INTEGER NOT NULL DEFAULT 0"
                ),
                "authorization_grant_id": "TEXT",
                "started_at": "TEXT",
                "completed_at": "TEXT",
            }

            for column, definition in migrations.items():
                if column not in existing_columns:
                    self._connection.execute(
                        f"ALTER TABLE execution_journal "
                        f"ADD COLUMN {column} {definition}"
                    )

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
            lease_owner=row["lease_owner"],
            lease_expires_at=row["lease_expires_at"],
            lease_kind=row["lease_kind"],
            fence_token=row["fence_token"],
            attempts=row["attempts"],
            side_effect_possible=bool(row["side_effect_possible"]),
            authorization_grant_id=row["authorization_grant_id"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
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


    def acquire_execution_lease(
        self,
        identity: ExecutionIdentity,
        owner: str,
        *,
        ttl_seconds: float = 30.0,
    ) -> tuple[ExecutionJournalRecord, bool]:
        """Acquire an execution lease only for a safe CLAIMED record."""
        values = self._values(identity)

        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("owner must be a non-empty string.")
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, (int, float))
            or not isfinite(ttl_seconds)
            or ttl_seconds <= 0
        ):
            raise ValueError("ttl_seconds must be a finite positive number.")

        owner = owner.strip()
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        expires_at = (
            now_dt + timedelta(seconds=float(ttl_seconds))
        ).isoformat()

        with self._lock:
            connection = self._connection
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    """
                    SELECT * FROM execution_journal
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                    """,
                    values[:3],
                ).fetchone()

                if row is None:
                    raise KeyError("Execution identity has not been claimed.")

                current = self._from_row(row)
                if current.identity != identity:
                    raise ExecutionIdentityConflict(
                        "Execution identity does not match journal record."
                    )

                acquired = False
                lease_available = current.lease_owner is None

                if current.lease_owner is not None:
                    # A malformed or missing expiry fails closed.
                    if current.lease_expires_at is not None:
                        try:
                            lease_expiry = datetime.fromisoformat(
                                current.lease_expires_at
                            )
                            lease_available = (
                                lease_expiry <= now_dt
                            )
                        except (TypeError, ValueError):
                            lease_available = False

                if (
                    current.state is ExecutionState.CLAIMED
                    and not current.side_effect_possible
                    and lease_available
                ):
                    cursor = connection.execute(
                        """
                        UPDATE execution_journal
                        SET lease_owner = ?,
                            lease_expires_at = ?,
                            lease_kind = 'execution',
                            fence_token = fence_token + 1,
                            attempts = attempts + 1,
                            updated_at = ?
                        WHERE trace_id = ?
                          AND iteration = ?
                          AND call_index = ?
                          AND state = ?
                          AND side_effect_possible = 0
                        """,
                        (
                            owner,
                            expires_at,
                            now,
                            *values[:3],
                            ExecutionState.CLAIMED.value,
                        ),
                    )
                    acquired = cursor.rowcount == 1

                updated = connection.execute(
                    """
                    SELECT * FROM execution_journal
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                    """,
                    values[:3],
                ).fetchone()

                connection.commit()
                return self._from_row(updated), acquired

            except Exception:
                connection.rollback()
                raise

    def recover_expired_execution_leases(
        self,
        *,
        limit: int = 100,
    ) -> list[ExecutionJournalRecord]:
        """Move expired dispatched executions to OUTCOME_UNKNOWN.

        This method never replays the original operation. It fences the
        expired worker and preserves uncertainty about possible side effects.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer.")

        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        recovered = []

        with self._lock:
            connection = self._connection
            connection.execute("BEGIN IMMEDIATE")
            try:
                rows = connection.execute(
                    """
                    SELECT *
                    FROM execution_journal
                    WHERE state IN (?, ?)
                      AND lease_kind = 'execution'
                    ORDER BY updated_at ASC
                    """,
                    (
                        ExecutionState.DISPATCHED.value,
                        ExecutionState.EXECUTING.value,
                    ),
                ).fetchall()

                for row in rows:
                    if len(recovered) >= limit:
                        break

                    owner = row["lease_owner"]
                    expiry_value = row["lease_expires_at"]
                    fence = row["fence_token"]

                    if (
                        not isinstance(owner, str)
                        or not owner.strip()
                        or not isinstance(expiry_value, str)
                        or not expiry_value.strip()
                        or isinstance(fence, bool)
                        or not isinstance(fence, int)
                        or fence < 0
                    ):
                        continue

                    try:
                        expiry = datetime.fromisoformat(expiry_value)
                    except (TypeError, ValueError):
                        continue

                    if expiry.tzinfo is None:
                        expiry = expiry.replace(tzinfo=timezone.utc)
                    if expiry > now_dt:
                        continue

                    old_note = row["note"] or ""
                    recovery_note = (
                        "Execution lease expired; outcome marked unknown. "
                        "Original operation was not replayed."
                    )
                    new_note = (
                        f"{old_note}\n{recovery_note}"
                        if old_note else recovery_note
                    )

                    cursor = connection.execute(
                        """
                        UPDATE execution_journal
                        SET state = ?,
                            side_effect_possible = 1,
                            lease_owner = NULL,
                            lease_expires_at = NULL,
                            lease_kind = NULL,
                            fence_token = fence_token + 1,
                            note = ?,
                            updated_at = ?
                        WHERE trace_id = ?
                          AND iteration = ?
                          AND call_index = ?
                          AND state = ?
                          AND lease_kind = 'execution'
                          AND lease_owner = ?
                          AND lease_expires_at = ?
                          AND fence_token = ?
                        """,
                        (
                            ExecutionState.OUTCOME_UNKNOWN.value,
                            new_note,
                            now,
                            row["trace_id"],
                            row["iteration"],
                            row["call_index"],
                            row["state"],
                            owner,
                            expiry_value,
                            fence,
                        ),
                    )

                    if cursor.rowcount != 1:
                        continue

                    updated = connection.execute(
                        """
                        SELECT *
                        FROM execution_journal
                        WHERE trace_id = ? AND iteration = ? AND call_index = ?
                        """,
                        (
                            row["trace_id"],
                            row["iteration"],
                            row["call_index"],
                        ),
                    ).fetchone()
                    recovered.append(self._from_row(updated))

                connection.commit()
                return recovered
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
        owner: str,
        fence_token: int,
        result: Any = _JOURNAL_UNSET,
        note: str | None | Any = _JOURNAL_UNSET,
    ) -> ExecutionJournalRecord:
        """Validate and atomically persist one lifecycle transition.

        Omitted result/note values preserve their previously stored values.
        Explicit None clears the corresponding value.
        """
        values = self._values(identity)

        if not isinstance(target, ExecutionState):
            raise TypeError("target must be an ExecutionState.")
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("owner must be a non-empty string.")
        if isinstance(fence_token, bool) or not isinstance(fence_token, int):
            raise ValueError("fence_token must be an integer.")
        if note is not _JOURNAL_UNSET and note is not None and not isinstance(note, str):
            raise TypeError("note must be a string or None.")

        owner = owner.strip()
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()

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

                if (
                    current.lease_kind != "execution"
                    or current.lease_owner != owner
                    or current.fence_token != fence_token
                ):
                    raise InvalidExecutionTransition(
                        "Execution lease ownership or fence mismatch."
                    )

                if not current.lease_expires_at:
                    raise InvalidExecutionTransition(
                        "Execution lease expiry is missing."
                    )

                try:
                    expiry = datetime.fromisoformat(current.lease_expires_at)
                except (TypeError, ValueError) as exc:
                    raise InvalidExecutionTransition(
                        "Execution lease expiry is malformed."
                    ) from exc

                if expiry.tzinfo is None:
                    expiry = expiry.replace(tzinfo=timezone.utc)
                if expiry <= now_dt:
                    raise InvalidExecutionTransition(
                        "Execution lease has expired."
                    )

                allowed = _ALLOWED_TRANSITIONS.get(current.state, set())
                if target not in allowed:
                    raise InvalidExecutionTransition(
                        f"Transition {current.state.value} -> "
                        f"{target.value} is not permitted."
                    )

                result_json = (
                    row["result_json"]
                    if result is _JOURNAL_UNSET
                    else self._serialize_result(result)
                )
                note_value = (
                    row["note"]
                    if note is _JOURNAL_UNSET
                    else note
                )

                terminal_states = {
                    ExecutionState.COMPLETED,
                    ExecutionState.FAILED,
                    ExecutionState.DENIED,
                    ExecutionState.REJECTED_AFTER_EFFECT,
                }
                clear_lease = (
                    target in terminal_states
                    or target is ExecutionState.OUTCOME_UNKNOWN
                )

                connection.execute("""
                    UPDATE execution_journal
                    SET state = ?,
                        result_json = ?,
                        note = ?,
                        side_effect_possible = CASE
                            WHEN ? = 1 THEN 1
                            ELSE side_effect_possible
                        END,
                        started_at = CASE
                            WHEN ? = 1 THEN COALESCE(started_at, ?)
                            ELSE started_at
                        END,
                        completed_at = CASE
                            WHEN ? = 1 THEN ?
                            ELSE completed_at
                        END,
                        lease_owner = CASE WHEN ? = 1 THEN NULL ELSE lease_owner END,
                        lease_expires_at = CASE WHEN ? = 1 THEN NULL ELSE lease_expires_at END,
                        lease_kind = CASE WHEN ? = 1 THEN NULL ELSE lease_kind END,
                        updated_at = ?
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                """, (
                    target.value,
                    result_json,
                    note_value,
                    int(target is ExecutionState.DISPATCHED),
                    int(target is ExecutionState.EXECUTING),
                    now,
                    int(target in terminal_states),
                    now,
                    int(clear_lease),
                    int(clear_lease),
                    int(clear_lease),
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

    def release_execution_lease(
        self,
        identity: ExecutionIdentity,
        owner: str,
        fence_token: int,
    ) -> ExecutionJournalRecord:
        """Release a pre-dispatch lease while no external effect is possible."""
        values = self._values(identity)

        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("owner must be a non-empty string.")
        if isinstance(fence_token, bool) or not isinstance(fence_token, int):
            raise ValueError("fence_token must be an integer.")

        owner = owner.strip()
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()

        with self._lock:
            connection = self._connection
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    """
                    SELECT * FROM execution_journal
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                    """,
                    values[:3],
                ).fetchone()

                if row is None:
                    raise KeyError("Execution identity has not been claimed.")

                current = self._from_row(row)
                if current.identity != identity:
                    raise ExecutionIdentityConflict(
                        "Execution identity does not match journal record."
                    )

                if (
                    current.state is not ExecutionState.CLAIMED
                    or current.side_effect_possible
                    or current.lease_kind != "execution"
                    or current.lease_owner != owner
                    or current.fence_token != fence_token
                ):
                    raise InvalidExecutionTransition(
                        "Execution lease cannot be released in this state."
                    )

                if not current.lease_expires_at:
                    raise InvalidExecutionTransition(
                        "Execution lease expiry is missing."
                    )

                try:
                    expiry = datetime.fromisoformat(current.lease_expires_at)
                except (TypeError, ValueError) as exc:
                    raise InvalidExecutionTransition(
                        "Execution lease expiry is malformed."
                    ) from exc

                if expiry.tzinfo is None:
                    expiry = expiry.replace(tzinfo=timezone.utc)
                if expiry <= now_dt:
                    raise InvalidExecutionTransition(
                        "Execution lease has expired."
                    )

                connection.execute(
                    """
                    UPDATE execution_journal
                    SET lease_owner = NULL,
                        lease_expires_at = NULL,
                        lease_kind = NULL,
                        updated_at = ?
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                    """,
                    (now, *values[:3]),
                )

                updated = connection.execute(
                    """
                    SELECT * FROM execution_journal
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                    """,
                    values[:3],
                ).fetchone()

                connection.commit()
                return self._from_row(updated)
            except Exception:
                connection.rollback()
                raise

    def acquire_reconciliation_lease(
        self,
        identity: ExecutionIdentity,
        owner: str,
        *,
        ttl_seconds: float = 30.0,
    ) -> tuple[ExecutionJournalRecord, bool]:
        """Atomically claim an uncertain record for evidence reconciliation."""
        values = self._values(identity)

        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("owner must be a non-empty string.")
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, (int, float))
            or not isfinite(ttl_seconds)
            or ttl_seconds <= 0
        ):
            raise ValueError("ttl_seconds must be a finite positive number.")

        owner = owner.strip()
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        expires_at = (
            now_dt + timedelta(seconds=float(ttl_seconds))
        ).isoformat()

        with self._lock:
            connection = self._connection
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    """
                    SELECT * FROM execution_journal
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                    """,
                    values[:3],
                ).fetchone()

                if row is None:
                    raise KeyError("Execution identity has not been claimed.")

                current = self._from_row(row)
                if current.identity != identity:
                    raise ExecutionIdentityConflict(
                        "Execution identity does not match journal record."
                    )

                eligible_state = current.state in {
                    ExecutionState.OUTCOME_UNKNOWN,
                    ExecutionState.RECONCILING,
                }

                # A lease must be either completely empty or a valid
                # reconciliation lease. Inconsistent metadata fails closed.
                lease_fields_clear = (
                    current.lease_owner is None
                    and current.lease_expires_at is None
                    and current.lease_kind is None
                )
                lease_available = (
                    current.state is ExecutionState.OUTCOME_UNKNOWN
                    and lease_fields_clear
                )

                valid_existing_lease = (
                    isinstance(current.lease_owner, str)
                    and bool(current.lease_owner.strip())
                    and isinstance(current.lease_expires_at, str)
                    and bool(current.lease_expires_at.strip())
                    and current.lease_kind == "reconciliation"
                )

                if (
                    current.state is ExecutionState.RECONCILING
                    and valid_existing_lease
                ):
                    try:
                        expiry = datetime.fromisoformat(
                            current.lease_expires_at
                        )
                        if expiry.tzinfo is None:
                            expiry = expiry.replace(tzinfo=timezone.utc)
                        lease_available = expiry <= now_dt
                    except (TypeError, ValueError, OverflowError):
                        lease_available = False

                acquired = False
                if eligible_state and lease_available:
                    cursor = connection.execute(
                        """
                        UPDATE execution_journal
                        SET state = ?,
                            lease_owner = ?,
                            lease_expires_at = ?,
                            lease_kind = 'reconciliation',
                            fence_token = fence_token + 1,
                            updated_at = ?
                        WHERE trace_id = ?
                          AND iteration = ?
                          AND call_index = ?
                          AND state IN (?, ?)
                        """,
                        (
                            ExecutionState.RECONCILING.value,
                            owner,
                            expires_at,
                            now,
                            *values[:3],
                            ExecutionState.OUTCOME_UNKNOWN.value,
                            ExecutionState.RECONCILING.value,
                        ),
                    )
                    acquired = cursor.rowcount == 1

                updated = connection.execute(
                    """
                    SELECT * FROM execution_journal
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                    """,
                    values[:3],
                ).fetchone()

                connection.commit()
                return self._from_row(updated), acquired
            except Exception:
                connection.rollback()
                raise

    def release_reconciliation_lease(
        self,
        identity: ExecutionIdentity,
        owner: str,
        fence_token: int,
    ) -> ExecutionJournalRecord:
        """Release a reconciliation lease without resolving uncertainty."""
        values = self._values(identity)
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("owner must be a non-empty string.")
        if isinstance(fence_token, bool) or not isinstance(fence_token, int):
            raise ValueError("fence_token must be an integer.")

        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()

        with self._lock:
            connection = self._connection
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    """
                    SELECT * FROM execution_journal
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                    """,
                    values[:3],
                ).fetchone()
                if row is None:
                    raise KeyError("Execution identity has not been claimed.")

                current = self._from_row(row)
                if current.identity != identity:
                    raise ExecutionIdentityConflict(
                        "Execution identity does not match journal record."
                    )

                if (
                    current.state is not ExecutionState.RECONCILING
                    or current.lease_kind != "reconciliation"
                    or current.lease_owner != owner.strip()
                    or current.fence_token != fence_token
                ):
                    raise InvalidExecutionTransition(
                        "Reconciliation lease ownership or fence mismatch."
                    )

                if not current.lease_expires_at:
                    raise InvalidExecutionTransition(
                        "Reconciliation lease expiry is missing."
                    )

                try:
                    expiry = datetime.fromisoformat(
                        current.lease_expires_at
                    )
                except (TypeError, ValueError, OverflowError) as exc:
                    raise InvalidExecutionTransition(
                        "Reconciliation lease expiry is malformed."
                    ) from exc

                if expiry.tzinfo is None:
                    expiry = expiry.replace(tzinfo=timezone.utc)
                if expiry <= now_dt:
                    raise InvalidExecutionTransition(
                        "Reconciliation lease has expired."
                    )

                connection.execute(
                    """
                    UPDATE execution_journal
                    SET state = ?,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        lease_kind = NULL,
                        updated_at = ?
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                    """,
                    (
                        ExecutionState.OUTCOME_UNKNOWN.value,
                        now,
                        *values[:3],
                    ),
                )
                updated = connection.execute(
                    """
                    SELECT * FROM execution_journal
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                    """,
                    values[:3],
                ).fetchone()
                connection.commit()
                return self._from_row(updated)
            except Exception:
                connection.rollback()
                raise

    def resolve_outcome_unknown(
        self,
        identity: ExecutionIdentity,
        target: ExecutionState,
        *,
        owner: str,
        fence_token: int,
        result: Any,
        note: str,
    ) -> ExecutionJournalRecord:
        """Resolve uncertainty only with the current reconciliation fence."""
        terminal_states = {
            ExecutionState.COMPLETED,
            ExecutionState.FAILED,
            ExecutionState.DENIED,
            ExecutionState.REJECTED_AFTER_EFFECT,
        }
        if target not in terminal_states:
            raise InvalidExecutionTransition(
                "Reconciliation target must be a terminal state."
            )
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("owner must be a non-empty string.")
        if isinstance(fence_token, bool) or not isinstance(fence_token, int):
            raise ValueError("fence_token must be an integer.")
        if not isinstance(note, str) or not note.strip():
            raise ValueError("Reconciliation note must be non-empty.")

        values = self._values(identity)
        result_json = self._serialize_result(result)
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()

        with self._lock:
            connection = self._connection
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    """
                    SELECT * FROM execution_journal
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                    """,
                    values[:3],
                ).fetchone()

                if row is None:
                    raise KeyError("Execution identity has not been claimed.")

                current = self._from_row(row)
                if current.identity != identity:
                    raise ExecutionIdentityConflict(
                        "Execution identity does not match journal record."
                    )

                if (
                    current.state is not ExecutionState.RECONCILING
                    or current.lease_kind != "reconciliation"
                    or current.lease_owner != owner.strip()
                    or current.fence_token != fence_token
                ):
                    raise InvalidExecutionTransition(
                        "Reconciliation lease ownership or fence mismatch."
                    )

                if not current.lease_expires_at:
                    raise InvalidExecutionTransition(
                        "Reconciliation lease expiry is missing."
                    )

                try:
                    expiry = datetime.fromisoformat(
                        current.lease_expires_at
                    )
                except (TypeError, ValueError, OverflowError) as exc:
                    raise InvalidExecutionTransition(
                        "Reconciliation lease expiry is malformed."
                    ) from exc

                if expiry.tzinfo is None:
                    expiry = expiry.replace(tzinfo=timezone.utc)
                if expiry <= now_dt:
                    raise InvalidExecutionTransition(
                        "Reconciliation lease has expired."
                    )

                connection.execute(
                    """
                    UPDATE execution_journal
                    SET state = ?,
                        result_json = ?,
                        note = ?,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        lease_kind = NULL,
                        completed_at = ?,
                        updated_at = ?
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                    """,
                    (
                        target.value,
                        result_json,
                        note,
                        now,
                        now,
                        *values[:3],
                    ),
                )

                updated = connection.execute(
                    """
                    SELECT * FROM execution_journal
                    WHERE trace_id = ? AND iteration = ? AND call_index = ?
                    """,
                    values[:3],
                ).fetchone()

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
            WHERE state NOT IN (?, ?, ?, ?)
        """
        params: list[Any] = [
            ExecutionState.COMPLETED.value,
            ExecutionState.FAILED.value,
            ExecutionState.DENIED.value,
            ExecutionState.REJECTED_AFTER_EFFECT.value,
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
        self,
        *,
        trace_id: str | None = None,
    ) -> list[ExecutionJournalRecord]:
        if trace_id is not None:
            if not isinstance(trace_id, str) or not trace_id.strip():
                raise ValueError("trace_id must be a non-empty string.")

        query = """
            SELECT * FROM execution_journal
            WHERE state IN (?, ?)
        """
        params: list[Any] = [
            ExecutionState.OUTCOME_UNKNOWN.value,
            ExecutionState.RECONCILING.value,
        ]
        if trace_id is not None:
            query += " AND trace_id = ?"
            params.append(trace_id)

        query += " ORDER BY updated_at ASC"

        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
        return [self._from_row(row) for row in rows]

    def close(self) -> None:
        self._connection.close()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
