"""Persistent knowledge repository and validated JSONL ingestion."""

import hashlib
import io
import json
import re
import secrets
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any
from urllib.parse import urlparse


_REQUIRED_FIELDS = (
    "title", "text", "url", "language", "source", "source_dump",
    "cleaning_version", "page_id", "revision_id", "revision_timestamp",
    "contributor_username", "contributor_id", "attribution_note",
    "license_note", "sha256",
)


@dataclass(frozen=True)
class IngestionReport:
    dataset_status: str
    records_seen: int
    inserted_documents: int
    existing_documents: int
    chunks_created: int
    manifest_sha256: str


class KnowledgeRepository:
    """SQLite is the durable source of truth for external knowledge."""

    def __init__(self, database_path: str | Path = "sinden_knowledge.db"):
        self.database_path = str(database_path)
        self._lock = RLock()

        if self.database_path != ":memory:":
            Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)

        self._connection = sqlite3.connect(
            self.database_path,
            timeout=30,
            isolation_level=None,
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row

        with self._lock:
            self._connection.execute("PRAGMA busy_timeout = 30000")
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._connection.execute("PRAGMA journal_mode = WAL")
            self._connection.execute("PRAGMA synchronous = FULL")
            self._connection.executescript("""
                CREATE TABLE IF NOT EXISTS knowledge_documents (
                    document_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    source_dump TEXT NOT NULL,
                    page_id TEXT NOT NULL,
                    revision_id TEXT NOT NULL,
                    revision_timestamp TEXT NOT NULL,
                    title TEXT NOT NULL,
                    url TEXT NOT NULL,
                    language TEXT NOT NULL,
                    cleaning_version TEXT NOT NULL,
                    contributor_username TEXT NOT NULL,
                    contributor_id TEXT NOT NULL,
                    attribution_note TEXT NOT NULL,
                    license_note TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(source, source_dump, page_id, revision_id)
                );

                CREATE INDEX IF NOT EXISTS idx_knowledge_title
                ON knowledge_documents(title);

                CREATE INDEX IF NOT EXISTS idx_knowledge_page
                ON knowledge_documents(source_dump, page_id);

                CREATE TABLE IF NOT EXISTS knowledge_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    char_start INTEGER NOT NULL,
                    char_end INTEGER NOT NULL,
                    FOREIGN KEY(document_id)
                        REFERENCES knowledge_documents(document_id)
                        ON DELETE CASCADE,
                    UNIQUE(document_id, ordinal)
                );

                CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_document
                ON knowledge_chunks(document_id, ordinal);

                CREATE TABLE IF NOT EXISTS knowledge_ingestion_runs (
                    run_id TEXT PRIMARY KEY,
                    dataset_sha256 TEXT NOT NULL,
                    manifest_sha256 TEXT NOT NULL,
                    chunk_size INTEGER NOT NULL,
                    overlap INTEGER NOT NULL,
                    dataset_status TEXT NOT NULL,
                    status TEXT NOT NULL,
                    last_line_number INTEGER NOT NULL DEFAULT 0,
                    records_seen INTEGER NOT NULL DEFAULT 0,
                    inserted_documents INTEGER NOT NULL DEFAULT 0,
                    existing_documents INTEGER NOT NULL DEFAULT 0,
                    chunks_created INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    completed_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_knowledge_runs_status
                ON knowledge_ingestion_runs(status, updated_at);
            """)

            columns = {
                row["name"]
                for row in self._connection.execute(
                    "PRAGMA table_info(knowledge_ingestion_runs)"
                ).fetchall()
            }
            if "owner_token" not in columns:
                self._connection.execute(
                    "ALTER TABLE knowledge_ingestion_runs ADD COLUMN owner_token TEXT"
                )
            if "lease_expires_at" not in columns:
                self._connection.execute(
                    "ALTER TABLE knowledge_ingestion_runs ADD COLUMN lease_expires_at REAL"
                )


    @staticmethod
    def _document_id(record: dict[str, Any]) -> str:
        identity = "\0".join((
            record["source"],
            record["source_dump"],
            record["page_id"],
            record["revision_id"],
        ))
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    @staticmethod
    def _make_chunks(
        document_id: str,
        content: str,
        chunk_size: int,
        overlap: int,
    ) -> list[tuple[str, int, str, int, int]]:
        chunks = []
        start = 0
        ordinal = 0
        length = len(content)

        while start < length:
            end = min(start + chunk_size, length)

            if end < length:
                boundary = content.rfind(" ", start + chunk_size // 2, end)
                if boundary > start:
                    end = boundary

            if end <= start:
                end = min(start + chunk_size, length)

            piece = content[start:end]
            chunk_digest = hashlib.sha256(piece.encode("utf-8")).hexdigest()
            chunk_id = hashlib.sha256(
                f"{document_id}\0{ordinal}\0{chunk_digest}".encode("utf-8")
            ).hexdigest()

            chunks.append((chunk_id, ordinal, piece, start, end))
            ordinal += 1

            if end >= length:
                break

            start = max(start + 1, end - overlap)

        return chunks

    def add_document(
        self,
        record: dict[str, Any],
        *,
        chunk_size: int = 1200,
        overlap: int = 150,
    ) -> tuple[bool, int]:
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if not isinstance(overlap, int) or isinstance(overlap, bool) or not 0 <= overlap < chunk_size:
            raise ValueError("overlap must be non-negative and smaller than chunk_size.")

        document_id = self._document_id(record)
        chunks = self._make_chunks(
            document_id, record["text"], chunk_size, overlap
        )

        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                existing = self._connection.execute(
                    """SELECT document_id, content_sha256
                       FROM knowledge_documents
                       WHERE source = ? AND source_dump = ?
                         AND page_id = ? AND revision_id = ?""",
                    (
                        record["source"], record["source_dump"],
                        record["page_id"], record["revision_id"],
                    ),
                ).fetchone()

                if existing:
                    if existing["content_sha256"] != record["sha256"]:
                        raise ValueError(
                            "Revision identity collision: existing content hash differs."
                        )
                    self._connection.commit()
                    return False, 0

                self._connection.execute(
                    """INSERT INTO knowledge_documents (
                        document_id, source, source_dump, page_id, revision_id,
                        revision_timestamp, title, url, language,
                        cleaning_version, contributor_username, contributor_id,
                        attribution_note, license_note, content_sha256, content
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        document_id,
                        record["source"], record["source_dump"],
                        record["page_id"], record["revision_id"],
                        record["revision_timestamp"], record["title"],
                        record["url"], record["language"],
                        record["cleaning_version"],
                        record["contributor_username"], record["contributor_id"],
                        record["attribution_note"], record["license_note"],
                        record["sha256"], record["text"],
                    ),
                )

                self._connection.executemany(
                    """INSERT INTO knowledge_chunks (
                        chunk_id, document_id, ordinal, content,
                        char_start, char_end
                    ) VALUES (?, ?, ?, ?, ?, ?)""",
                    [
                        (chunk_id, document_id, ordinal, content, start, end)
                        for chunk_id, ordinal, content, start, end in chunks
                    ],
                )
                self._connection.commit()
                return True, len(chunks)

            except Exception:
                self._connection.rollback()
                raise

    def begin_ingestion_run(
        self,
        *,
        run_id: str,
        dataset_sha256: str,
        manifest_sha256: str,
        chunk_size: int,
        overlap: int,
        dataset_status: str,
        owner_token: str,
        lease_seconds: int = 900,
    ) -> dict[str, Any]:
        """Create/resume a run only when its lease can be claimed."""
        if not isinstance(owner_token, str) or not owner_token:
            raise ValueError("A non-empty owner token is required.")
        if not isinstance(lease_seconds, int) or isinstance(lease_seconds, bool) or lease_seconds <= 0:
            raise ValueError("lease_seconds must be a positive integer.")

        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                now = time.time()
                self._connection.execute(
                    """INSERT OR IGNORE INTO knowledge_ingestion_runs (
                        run_id, dataset_sha256, manifest_sha256,
                        chunk_size, overlap, dataset_status, status
                    ) VALUES (?, ?, ?, ?, ?, ?, 'RUNNING')""",
                    (
                        run_id, dataset_sha256, manifest_sha256,
                        chunk_size, overlap, dataset_status,
                    ),
                )
                row = self._connection.execute(
                    "SELECT * FROM knowledge_ingestion_runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()

                expected = {
                    "dataset_sha256": dataset_sha256,
                    "manifest_sha256": manifest_sha256,
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                    "dataset_status": dataset_status,
                }
                if row is None or any(row[key] != value for key, value in expected.items()):
                    raise ValueError("Ingestion run identity conflict.")

                if row["status"] == "COMPLETED":
                    self._connection.commit()
                    return dict(row)

                active_elsewhere = (
                    row["status"] == "RUNNING"
                    and row["owner_token"] not in (None, owner_token)
                    and row["lease_expires_at"] is not None
                    and row["lease_expires_at"] > now
                )
                if active_elsewhere:
                    raise RuntimeError("Ingestion run is leased by another worker.")

                if row["status"] not in {"RUNNING", "FAILED"}:
                    raise ValueError("Ingestion run cannot be claimed.")

                self._connection.execute(
                    """UPDATE knowledge_ingestion_runs
                       SET status = 'RUNNING', error = NULL,
                           owner_token = ?, lease_expires_at = ?,
                           updated_at = CURRENT_TIMESTAMP
                       WHERE run_id = ?""",
                    (owner_token, now + lease_seconds, run_id),
                )
                row = self._connection.execute(
                    "SELECT * FROM knowledge_ingestion_runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                self._connection.commit()
                return dict(row)
            except Exception:
                self._connection.rollback()
                raise

    def renew_ingestion_run(
        self, run_id: str, owner_token: str, lease_seconds: int = 900
    ) -> None:
        if not isinstance(lease_seconds, int) or isinstance(lease_seconds, bool) or lease_seconds <= 0:
            raise ValueError("lease_seconds must be a positive integer.")
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                now = time.time()
                cursor = self._connection.execute(
                    """UPDATE knowledge_ingestion_runs
                       SET lease_expires_at = ?, updated_at = CURRENT_TIMESTAMP
                       WHERE run_id = ? AND status = 'RUNNING'
                         AND owner_token = ? AND lease_expires_at > ?""",
                    (now + lease_seconds, run_id, owner_token, now),
                )
                if cursor.rowcount != 1:
                    raise RuntimeError(
                        "Ingestion lease is no longer owned by this worker."
                    )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
    def process_ingestion_record(
        self,
        *,
        run_id: str,
        owner_token: str,
        line_number: int,
        record: dict[str, Any],
        chunk_size: int,
        overlap: int,
        lease_seconds: int = 900,
    ) -> tuple[bool, int]:
        """Atomically commit a record, its chunks, checkpoint, and lease renewal."""
        if not isinstance(lease_seconds, int) or isinstance(lease_seconds, bool) or lease_seconds <= 0:
            raise ValueError("lease_seconds must be a positive integer.")
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if not isinstance(overlap, int) or isinstance(overlap, bool) or not 0 <= overlap < chunk_size:
            raise ValueError("overlap must be non-negative and smaller than chunk_size.")

        document_id = self._document_id(record)
        chunks = self._make_chunks(document_id, record["text"], chunk_size, overlap)

        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                now = time.time()
                run = self._connection.execute(
                    "SELECT * FROM knowledge_ingestion_runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()

                if (
                    run is None
                    or run["status"] != "RUNNING"
                    or run["owner_token"] != owner_token
                    or run["lease_expires_at"] is None
                    or run["lease_expires_at"] <= now
                ):
                    raise RuntimeError("Ingestion lease is not valid for this worker.")

                if line_number != run["last_line_number"] + 1:
                    raise ValueError("Ingestion checkpoint must advance by exactly one line.")

                existing = self._connection.execute(
                    """SELECT document_id, content_sha256
                       FROM knowledge_documents
                       WHERE source = ? AND source_dump = ?
                         AND page_id = ? AND revision_id = ?""",
                    (
                        record["source"], record["source_dump"],
                        record["page_id"], record["revision_id"],
                    ),
                ).fetchone()

                was_inserted = existing is None
                chunk_count = 0

                if existing:
                    if existing["content_sha256"] != record["sha256"]:
                        raise ValueError(
                            "Revision identity collision: existing content hash differs."
                        )
                else:
                    self._connection.execute(
                        """INSERT INTO knowledge_documents (
                            document_id, source, source_dump, page_id, revision_id,
                            revision_timestamp, title, url, language,
                            cleaning_version, contributor_username, contributor_id,
                            attribution_note, license_note, content_sha256, content
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            document_id, record["source"], record["source_dump"],
                            record["page_id"], record["revision_id"],
                            record["revision_timestamp"], record["title"],
                            record["url"], record["language"],
                            record["cleaning_version"], record["contributor_username"],
                            record["contributor_id"], record["attribution_note"],
                            record["license_note"], record["sha256"], record["text"],
                        ),
                    )
                    self._connection.executemany(
                        """INSERT INTO knowledge_chunks (
                            chunk_id, document_id, ordinal, content, char_start, char_end
                        ) VALUES (?, ?, ?, ?, ?, ?)""",
                        [
                            (chunk_id, document_id, ordinal, content, start, end)
                            for chunk_id, ordinal, content, start, end in chunks
                        ],
                    )
                    chunk_count = len(chunks)

                self._connection.execute(
                    """UPDATE knowledge_ingestion_runs
                       SET last_line_number = ?,
                           records_seen = records_seen + 1,
                           inserted_documents = inserted_documents + ?,
                           existing_documents = existing_documents + ?,
                           chunks_created = chunks_created + ?,
                           lease_expires_at = ?,
                           updated_at = CURRENT_TIMESTAMP
                       WHERE run_id = ? AND owner_token = ? AND status = 'RUNNING'
                         AND lease_expires_at > ?""",
                    (
                        line_number, int(was_inserted), int(not was_inserted),
                        chunk_count, now + lease_seconds, run_id, owner_token, now,
                    ),
                )
                if self._connection.execute("SELECT changes()").fetchone()[0] != 1:
                    raise RuntimeError("Ingestion lease expired before record commit.")
                self._connection.commit()
                return was_inserted, chunk_count
            except Exception:
                self._connection.rollback()
                raise

    def fail_ingestion_run(
        self, run_id: str, owner_token: str, error: str
    ) -> None:
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                now = time.time()
                self._connection.execute(
                    """UPDATE knowledge_ingestion_runs
                       SET status = 'FAILED', error = ?,
                           owner_token = NULL, lease_expires_at = NULL,
                           updated_at = CURRENT_TIMESTAMP
                       WHERE run_id = ? AND status = 'RUNNING'
                         AND owner_token = ? AND lease_expires_at > ?""",
                    (str(error)[:2000], run_id, owner_token, now),
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise

    def complete_ingestion_run(
        self,
        run_id: str,
        owner_token: str,
        expected_documents: int,
    ) -> dict[str, Any]:
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                now = time.time()
                row = self._connection.execute(
                    "SELECT * FROM knowledge_ingestion_runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()

                if (
                    row is None
                    or row["status"] != "RUNNING"
                    or row["owner_token"] != owner_token
                    or row["lease_expires_at"] is None
                    or row["lease_expires_at"] <= now
                ):
                    raise RuntimeError("Ingestion lease is not valid for completion.")

                if row["records_seen"] != expected_documents:
                    raise ValueError(
                        f"Manifest document count mismatch: expected "
                        f"{expected_documents}, got {row['records_seen']}."
                    )

                self._connection.execute(
                    """UPDATE knowledge_ingestion_runs
                       SET status = 'COMPLETED', error = NULL,
                           owner_token = NULL, lease_expires_at = NULL,
                           completed_at = CURRENT_TIMESTAMP,
                           updated_at = CURRENT_TIMESTAMP
                       WHERE run_id = ? AND owner_token = ? AND status = 'RUNNING'
                         AND lease_expires_at > ?""",
                    (run_id, owner_token, now),
                )
                if self._connection.execute("SELECT changes()").fetchone()[0] != 1:
                    raise RuntimeError("Ingestion lease expired before completion.")
                completed = self._connection.execute(
                    "SELECT * FROM knowledge_ingestion_runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                if completed["status"] != "COMPLETED":
                    raise RuntimeError("Ingestion run cannot be completed.")
                self._connection.commit()
                return dict(completed)
            except Exception:
                self._connection.rollback()
                raise

    def get_ingestion_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM knowledge_ingestion_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM knowledge_documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return dict(row) if row else None

    def search_chunks(
        self,
        query: str,
        *,
        limit: int = 10,
        source_dump: str | None = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError("limit must be a non-negative integer.")
        if limit == 0:
            return []

        sql = """
            SELECT c.chunk_id, c.document_id, c.ordinal, c.content,
                   c.char_start, c.char_end, d.title, d.url, d.language,
                   d.source, d.source_dump, d.page_id, d.revision_id,
                   d.revision_timestamp, d.cleaning_version,
                   d.contributor_username, d.contributor_id,
                   d.attribution_note, d.license_note, d.content_sha256
            FROM knowledge_chunks c
            JOIN knowledge_documents d ON d.document_id = c.document_id
            WHERE instr(lower(c.content), lower(?)) > 0
        """
        params: list[Any] = [query.strip()]

        if source_dump is not None:
            sql += " AND d.source_dump = ?"
            params.append(source_dump)

        sql += " ORDER BY d.revision_timestamp DESC, c.ordinal ASC LIMIT ?"
        params.append(limit)

        with self._lock:
            rows = self._connection.execute(sql, params).fetchall()

        return [dict(row) for row in rows]

    def count_documents(self) -> int:
        with self._lock:
            return self._connection.execute(
                "SELECT COUNT(*) FROM knowledge_documents"
            ).fetchone()[0]

    def count_chunks(self) -> int:
        with self._lock:
            return self._connection.execute(
                "SELECT COUNT(*) FROM knowledge_chunks"
            ).fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


class KnowledgeIngestionService:
    """Validates Wikipedia JSONL and ingests it into durable SQLite storage."""

    def __init__(
        self,
        repository: KnowledgeRepository,
        *,
        chunk_size: int = 1200,
        overlap: int = 150,
    ):
        if not isinstance(repository, KnowledgeRepository):
            raise TypeError("repository must be a KnowledgeRepository.")
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if not isinstance(overlap, int) or isinstance(overlap, bool) or not 0 <= overlap < chunk_size:
            raise ValueError("overlap must be non-negative and smaller than chunk_size.")

        self.repository = repository
        self.chunk_size = chunk_size
        self.overlap = overlap

    @staticmethod
    def _validate_manifest(dataset: Path, manifest_path: Path, allow_partial: bool):
        if not dataset.is_file():
            raise FileNotFoundError(dataset)
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)

        try:
            manifest_bytes = manifest_path.read_bytes()
            manifest = json.loads(manifest_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("Manifest is not valid UTF-8 JSON.") from error

        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

        if not isinstance(manifest, dict) or manifest.get("manifest_version") != 1:
            raise ValueError("Unsupported or invalid manifest.")

        status = manifest.get("dataset_status")
        if status not in {"complete", "partial"}:
            raise ValueError("Invalid dataset status.")
        if status == "partial" and not allow_partial:
            raise ValueError("Partial dataset rejected.")

        output = manifest.get("output")
        if not isinstance(output, dict):
            raise ValueError("Manifest output section is invalid.")
        if output.get("filename") != dataset.name:
            raise ValueError("Dataset filename does not match manifest.")
        if output.get("format") != "jsonl" or output.get("encoding") != "utf-8":
            raise ValueError("Unsupported dataset format or encoding.")

        expected_size = output.get("size_bytes")
        if not isinstance(expected_size, int) or isinstance(expected_size, bool) or expected_size < 0:
            raise ValueError("Invalid manifest output size.")

        expected_hash = output.get("sha256")
        if not isinstance(expected_hash, str) or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None:
            raise ValueError("Invalid manifest SHA-256.")

        if dataset.stat().st_size != expected_size:
            raise ValueError("Dataset size mismatch.")

        digest = hashlib.sha256()
        with dataset.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        actual_hash = digest.hexdigest()
        if actual_hash != expected_hash:
            raise ValueError("Dataset SHA-256 mismatch.")

        expected_documents = manifest.get("documents")
        if not isinstance(expected_documents, int) or isinstance(expected_documents, bool) or expected_documents < 0:
            raise ValueError("Invalid manifest document count.")

        return manifest, actual_hash, manifest_sha256

    @staticmethod
    def _validate_record(record: Any, expected_cleaning_version: str) -> dict[str, Any]:
        if not isinstance(record, dict):
            raise ValueError("JSONL record must be an object.")

        missing = [field for field in _REQUIRED_FIELDS if field not in record]
        if missing:
            raise ValueError(f"Missing required fields: {', '.join(missing)}")

        for field in _REQUIRED_FIELDS:
            if not isinstance(record[field], str):
                raise ValueError(f"Field {field} must be a string.")

        for field in (
            "title", "text", "url", "language", "source", "source_dump",
            "cleaning_version", "page_id", "revision_id",
            "revision_timestamp", "attribution_note", "license_note",
        ):
            if not record[field].strip():
                raise ValueError(f"Field {field} cannot be empty.")

        if record["cleaning_version"] != expected_cleaning_version:
            raise ValueError("Record cleaning version does not match manifest.")

        if record["language"] != "id":
            raise ValueError("Expected Indonesian Wikipedia record (language=id).")

        parsed_url = urlparse(record["url"])
        if parsed_url.scheme != "https" or parsed_url.hostname != "id.wikipedia.org":
            raise ValueError("Record URL is not an Indonesian Wikipedia HTTPS URL.")

        if re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None:
            raise ValueError("Invalid record SHA-256.")

        actual_hash = hashlib.sha256(record["text"].encode("utf-8")).hexdigest()
        if actual_hash != record["sha256"]:
            raise ValueError("Record text SHA-256 mismatch.")

        return record

    def ingest_jsonl(
        self,
        dataset_path: str | Path,
        manifest_path: str | Path | None = None,
        *,
        allow_partial: bool = False,
    ) -> IngestionReport:
        dataset = Path(dataset_path)
        manifest = (
            Path(manifest_path)
            if manifest_path is not None
            else dataset.with_suffix(".manifest.json")
        )

        metadata, dataset_hash, manifest_hash = self._validate_manifest(
            dataset, manifest, allow_partial
        )

        identity = json.dumps(
            {
                "dataset_sha256": dataset_hash,
                "manifest_sha256": manifest_hash,
                "chunk_size": self.chunk_size,
                "overlap": self.overlap,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        run_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()

        # Ingest only from a private snapshot whose bytes match the manifest.
        expected_size = metadata["output"]["size_bytes"]
        snapshot_digest = hashlib.sha256()
        snapshot_size = 0

        with tempfile.TemporaryFile(mode="w+b") as snapshot:
            with dataset.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    snapshot.write(block)
                    snapshot_digest.update(block)
                    snapshot_size += len(block)

            if snapshot_size != expected_size:
                raise ValueError("Dataset changed while creating ingestion snapshot.")
            if snapshot_digest.hexdigest() != dataset_hash:
                raise ValueError("Dataset SHA-256 changed while creating ingestion snapshot.")

            snapshot.seek(0)
            owner_token = secrets.token_urlsafe(32)
            lease_seconds = 900

            run = self.repository.begin_ingestion_run(
                run_id=run_id,
                dataset_sha256=dataset_hash,
                manifest_sha256=manifest_hash,
                chunk_size=self.chunk_size,
                overlap=self.overlap,
                dataset_status=metadata["dataset_status"],
                owner_token=owner_token,
                lease_seconds=lease_seconds,
            )

            if run["status"] == "COMPLETED":
                return IngestionReport(
                    dataset_status=run["dataset_status"],
                    records_seen=run["records_seen"],
                    inserted_documents=0,
                    existing_documents=run["records_seen"],
                    chunks_created=0,
                    manifest_sha256=manifest_hash,
                )

            try:
                cleaning_version = metadata.get("cleaning_version")
                if not isinstance(cleaning_version, str) or not cleaning_version:
                    raise ValueError("Manifest cleaning version is missing.")

                last_line = run["last_line_number"]

                with io.TextIOWrapper(snapshot, encoding="utf-8") as stream:
                    for line_number, line in enumerate(stream, start=1):
                        if line_number <= last_line:
                            continue

                        # Confirm ownership before parsing/processing each new line.
                        self.repository.renew_ingestion_run(
                            run_id, owner_token, lease_seconds
                        )

                        if not line.strip():
                            raise ValueError(f"Empty JSONL line at {line_number}.")

                        try:
                            raw_record = json.loads(line)
                        except json.JSONDecodeError as error:
                            raise ValueError(
                                f"Invalid JSON at line {line_number}."
                            ) from error

                        record = self._validate_record(raw_record, cleaning_version)

                        self.repository.process_ingestion_record(
                            run_id=run_id,
                            owner_token=owner_token,
                            line_number=line_number,
                            record=record,
                            chunk_size=self.chunk_size,
                            overlap=self.overlap,
                            lease_seconds=lease_seconds,
                        )

                completed = self.repository.complete_ingestion_run(
                    run_id, owner_token, metadata["documents"]
                )
            except Exception as error:
                # A stale worker cannot fail a run now owned by another worker.
                self.repository.fail_ingestion_run(
                    run_id, owner_token, repr(error)
                )
                raise

        return IngestionReport(
            dataset_status=completed["dataset_status"],
            records_seen=completed["records_seen"],
            inserted_documents=completed["inserted_documents"],
            existing_documents=completed["existing_documents"],
            chunks_created=completed["chunks_created"],
            manifest_sha256=manifest_hash,
        )
