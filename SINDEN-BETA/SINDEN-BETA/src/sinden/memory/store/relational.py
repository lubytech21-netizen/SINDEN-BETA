"""SQLite-backed persistent relational memory."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4


class RelationalMemoryStore:
    """Persistent key-record memory using Python's SQLite driver."""

    def __init__(self, database_path: str | Path = "sinden_memory.db") -> None:
        self.database_path = str(database_path)
        self._lock = RLock()
        self._connection = sqlite3.connect(
            self.database_path,
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row
        with self._lock:
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._connection.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)
            self._connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_memories_namespace
                ON memories(namespace)
            """)
            self._connection.commit()

    def add(
        self,
        namespace: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("namespace must be a non-empty string.")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be a non-empty string.")
        metadata = metadata or {}
        if not isinstance(metadata, dict):
            raise TypeError("metadata must be a dictionary.")

        # Validate JSON serialization before writing to the database.
        encoded = json.dumps(metadata, ensure_ascii=False)
        memory_id = str(uuid4())
        created_at = datetime.now(timezone.utc).isoformat()

        with self._lock:
            self._connection.execute(
                """INSERT INTO memories
                   (memory_id, namespace, content, metadata_json, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (memory_id, namespace, content, encoded, created_at),
            )
            self._connection.commit()
        return memory_id

    def get(self, memory_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM memories WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
        return self._decode(row) if row else None

    def search(
        self,
        query: str,
        *,
        namespace: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str):
            raise TypeError("query must be a string.")
        if limit < 0:
            raise ValueError("limit cannot be negative.")
        if limit == 0:
            return []

        sql = "SELECT * FROM memories"
        params: list[Any] = []
        if namespace is not None:
            sql += " WHERE namespace = ?"
            params.append(namespace)
        sql += " ORDER BY created_at DESC"

        with self._lock:
            rows = self._connection.execute(sql, params).fetchall()

        needle = query.casefold()
        matches = [
            self._decode(row)
            for row in rows
            if needle in row["content"].casefold()
        ]
        return matches[:limit]

    def delete(self, memory_id: str) -> bool:
        with self._lock:
            cursor = self._connection.execute(
                "DELETE FROM memories WHERE memory_id = ?",
                (memory_id,),
            )
            self._connection.commit()
            return cursor.rowcount > 0

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "memory_id": row["memory_id"],
            "namespace": row["namespace"],
            "content": row["content"],
            "metadata": json.loads(row["metadata_json"]),
            "created_at": row["created_at"],
        }

    def __enter__(self) -> "RelationalMemoryStore":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
