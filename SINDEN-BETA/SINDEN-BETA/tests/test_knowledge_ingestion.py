import hashlib
import json

import pytest

from sinden.memory import KnowledgeIngestionService, KnowledgeRepository


def make_record(page="10", revision="100", text=None):
    content = text or "Jakarta adalah ibu kota Indonesia. " * 30
    return {
        "title": f"Artikel {page}",
        "text": content,
        "url": f"https://id.wikipedia.org/wiki/Artikel_{page}",
        "language": "id",
        "source": "wikipedia",
        "source_dump": "idwiki-test.xml.bz2",
        "cleaning_version": "v8",
        "page_id": str(page),
        "revision_id": str(revision),
        "revision_timestamp": "2026-11-01T00:00:00Z",
        "contributor_username": "Editor",
        "contributor_id": "123",
        "attribution_note": "Wikipedia contributor attribution.",
        "license_note": "See source license terms.",
        "sha256": hashlib.sha256(content.encode()).hexdigest(),
    }


def make_dataset(tmp_path, records, status="complete"):
    dataset = tmp_path / "sample.jsonl"
    manifest = tmp_path / "sample.manifest.json"

    dataset.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )
    manifest.write_text(json.dumps({
        "manifest_version": 1,
        "dataset_status": status,
        "cleaning_version": "v8",
        "documents": len(records),
        "output": {
            "filename": dataset.name,
            "format": "jsonl",
            "encoding": "utf-8",
            "size_bytes": dataset.stat().st_size,
            "sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        },
    }), encoding="utf-8")
    return dataset, manifest


def test_ingestion_persists_documents_and_chunks(tmp_path):
    dataset, manifest = make_dataset(tmp_path, [make_record()])
    db = tmp_path / "knowledge.db"

    repo = KnowledgeRepository(db)
    report = KnowledgeIngestionService(
        repo, chunk_size=100, overlap=20
    ).ingest_jsonl(dataset, manifest)

    assert report.inserted_documents == 1
    assert report.chunks_created > 1
    assert repo.count_documents() == 1
    assert repo.count_chunks() == report.chunks_created
    assert repo.search_chunks("ibu kota")
    repo.close()

    reopened = KnowledgeRepository(db)
    assert reopened.count_documents() == 1
    reopened.close()


def test_ingestion_is_idempotent(tmp_path):
    dataset, manifest = make_dataset(tmp_path, [make_record()])
    repo = KnowledgeRepository(":memory:")
    service = KnowledgeIngestionService(repo)

    first = service.ingest_jsonl(dataset, manifest)
    second = service.ingest_jsonl(dataset, manifest)

    assert first.inserted_documents == 1
    assert second.inserted_documents == 0
    assert second.existing_documents == 1
    assert second.chunks_created == 0
    assert repo.count_documents() == 1
    repo.close()


def test_distinct_revisions_are_preserved(tmp_path):
    records = [
        make_record("10", "100", "Versi lama artikel. " * 20),
        make_record("10", "101", "Versi baru artikel. " * 20),
    ]
    dataset, manifest = make_dataset(tmp_path, records)
    repo = KnowledgeRepository(":memory:")

    report = KnowledgeIngestionService(repo).ingest_jsonl(dataset, manifest)

    assert report.inserted_documents == 2
    assert repo.count_documents() == 2
    repo.close()


def test_revision_identity_collision_is_rejected(tmp_path):
    records = [
        make_record(),
        make_record(text="Konten berbeda untuk revision yang sama. " * 20),
    ]
    dataset, manifest = make_dataset(tmp_path, records)
    repo = KnowledgeRepository(":memory:")

    with pytest.raises(ValueError, match="identity collision"):
        KnowledgeIngestionService(repo).ingest_jsonl(dataset, manifest)

    assert repo.count_documents() == 1
    repo.close()


def test_partial_dataset_requires_opt_in(tmp_path):
    dataset, manifest = make_dataset(
        tmp_path, [make_record()], status="partial"
    )
    repo = KnowledgeRepository(":memory:")
    service = KnowledgeIngestionService(repo)

    with pytest.raises(ValueError, match="Partial dataset rejected"):
        service.ingest_jsonl(dataset, manifest)

    assert repo.count_documents() == 0

    report = service.ingest_jsonl(
        dataset, manifest, allow_partial=True
    )
    assert report.dataset_status == "partial"
    assert report.inserted_documents == 1
    repo.close()


def test_dataset_hash_mismatch_is_rejected(tmp_path):
    dataset, manifest = make_dataset(tmp_path, [make_record()])
    dataset.write_text(dataset.read_text() + "{}\n", encoding="utf-8")
    repo = KnowledgeRepository(":memory:")

    with pytest.raises(ValueError, match="size mismatch|SHA-256 mismatch"):
        KnowledgeIngestionService(repo).ingest_jsonl(dataset, manifest)

    assert repo.count_documents() == 0
    repo.close()


def test_record_content_hash_mismatch_is_rejected(tmp_path):
    record = make_record()
    record["text"] += "Konten dimodifikasi."
    dataset, manifest = make_dataset(tmp_path, [record])
    repo = KnowledgeRepository(":memory:")

    with pytest.raises(ValueError, match="text SHA-256 mismatch"):
        KnowledgeIngestionService(repo).ingest_jsonl(dataset, manifest)

    assert repo.count_documents() == 0
    repo.close()


def test_invalid_json_after_valid_record_is_not_reported_as_success(tmp_path):
    dataset, manifest = make_dataset(tmp_path, [make_record()])
    with dataset.open("a", encoding="utf-8") as stream:
        stream.write("not-json\n")

    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    metadata["output"]["size_bytes"] = dataset.stat().st_size
    metadata["output"]["sha256"] = hashlib.sha256(
        dataset.read_bytes()
    ).hexdigest()
    metadata["documents"] = 2
    manifest.write_text(json.dumps(metadata), encoding="utf-8")

    repo = KnowledgeRepository(":memory:")
    with pytest.raises(ValueError, match="Invalid JSON"):
        KnowledgeIngestionService(repo).ingest_jsonl(dataset, manifest)

    # Per-document commit: the valid first record remains and is safe to retry.
    assert repo.count_documents() == 1
    repo.close()


def test_invalid_chunk_configuration_is_rejected():
    repo = KnowledgeRepository(":memory:")
    with pytest.raises(ValueError):
        KnowledgeIngestionService(repo, chunk_size=10, overlap=10)
    repo.close()


def test_document_chunks_and_checkpoint_are_atomic(tmp_path):
    dataset, manifest = make_dataset(
        tmp_path, [make_record("10", "100", "Artikel uji. " * 40)]
    )
    repo = KnowledgeRepository(tmp_path / "atomic.db")
    service = KnowledgeIngestionService(repo)

    with repo._lock:
        repo._connection.execute("""
            CREATE TRIGGER reject_knowledge_chunk
            BEFORE INSERT ON knowledge_chunks
            BEGIN
                SELECT RAISE(ABORT, 'simulated chunk failure');
            END
        """)

    with pytest.raises(Exception, match="simulated chunk failure"):
        service.ingest_jsonl(dataset, manifest)

    assert repo.count_documents() == 0
    assert repo.count_chunks() == 0

    with repo._lock:
        run = repo._connection.execute(
            "SELECT * FROM knowledge_ingestion_runs"
        ).fetchone()

    assert run["status"] == "FAILED"
    assert run["last_line_number"] == 0
    assert run["records_seen"] == 0

    with repo._lock:
        repo._connection.execute(
            "DROP TRIGGER reject_knowledge_chunk"
        )

    report = service.ingest_jsonl(dataset, manifest)

    assert report.records_seen == 1
    assert report.inserted_documents == 1
    assert repo.count_documents() == 1
    assert repo.count_chunks() > 0

    with repo._lock:
        run = repo._connection.execute(
            "SELECT * FROM knowledge_ingestion_runs"
        ).fetchone()

    assert run["status"] == "COMPLETED"
    assert run["last_line_number"] == 1
    repo.close()


def test_ingestion_resumes_after_intermediate_failure(tmp_path, monkeypatch):
    records = [
        make_record("10", "100", "Artikel pertama. " * 40),
        make_record("11", "101", "Artikel kedua. " * 40),
        make_record("12", "102", "Artikel ketiga. " * 40),
    ]
    dataset, manifest = make_dataset(tmp_path, records)
    repo = KnowledgeRepository(tmp_path / "resume.db")
    service = KnowledgeIngestionService(repo)

    original = repo.process_ingestion_record
    calls = {"count": 0}

    def fail_on_second_record(**kwargs):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("simulated interruption")
        return original(**kwargs)

    monkeypatch.setattr(
        repo, "process_ingestion_record", fail_on_second_record
    )

    with pytest.raises(RuntimeError, match="simulated interruption"):
        service.ingest_jsonl(dataset, manifest)

    with repo._lock:
        run = repo._connection.execute(
            "SELECT * FROM knowledge_ingestion_runs"
        ).fetchone()

    assert run["status"] == "FAILED"
    assert run["last_line_number"] == 1
    assert run["records_seen"] == 1
    assert repo.count_documents() == 1

    monkeypatch.setattr(repo, "process_ingestion_record", original)

    report = service.ingest_jsonl(dataset, manifest)

    assert report.records_seen == 3
    assert report.inserted_documents == 3
    assert repo.count_documents() == 3

    with repo._lock:
        run = repo._connection.execute(
            "SELECT * FROM knowledge_ingestion_runs"
        ).fetchone()

    assert run["status"] == "COMPLETED"
    assert run["last_line_number"] == 3
    assert run["records_seen"] == 3
    repo.close()


def _claim_test_run(repo, run_id, owner_token, lease_seconds=60):
    return repo.begin_ingestion_run(
        run_id=run_id,
        dataset_sha256="a" * 64,
        manifest_sha256="b" * 64,
        chunk_size=100,
        overlap=20,
        dataset_status="complete",
        owner_token=owner_token,
        lease_seconds=lease_seconds,
    )


def test_active_ingestion_lease_rejects_second_worker():
    repo = KnowledgeRepository(":memory:")
    _claim_test_run(repo, "lease-active", "worker-A")

    with pytest.raises(RuntimeError, match="leased by another worker"):
        _claim_test_run(repo, "lease-active", "worker-B")

    run = repo.get_ingestion_run("lease-active")
    assert run["owner_token"] == "worker-A"
    assert run["status"] == "RUNNING"
    repo.close()


def test_expired_lease_takeover_rejects_stale_worker():
    repo = KnowledgeRepository(":memory:")
    _claim_test_run(repo, "lease-takeover", "worker-A")

    with repo._lock:
        repo._connection.execute(
            """UPDATE knowledge_ingestion_runs
               SET lease_expires_at = 0 WHERE run_id = ?""",
            ("lease-takeover",),
        )

    _claim_test_run(repo, "lease-takeover", "worker-B")

    record = make_record()
    with pytest.raises(RuntimeError, match="lease is not valid"):
        repo.process_ingestion_record(
            run_id="lease-takeover",
            owner_token="worker-A",
            line_number=1,
            record=record,
            chunk_size=100,
            overlap=20,
        )

    # A stale worker must not be able to fail the new owner's run.
    repo.fail_ingestion_run("lease-takeover", "worker-A", "stale failure")

    with pytest.raises(RuntimeError, match="lease is not valid"):
        repo.complete_ingestion_run(
            "lease-takeover", "worker-A", expected_documents=0
        )

    run = repo.get_ingestion_run("lease-takeover")
    assert run["status"] == "RUNNING"
    assert run["owner_token"] == "worker-B"
    assert run["error"] is None
    assert repo.count_documents() == 0

    # The current owner can still process and complete the run.
    repo.process_ingestion_record(
        run_id="lease-takeover",
        owner_token="worker-B",
        line_number=1,
        record=record,
        chunk_size=100,
        overlap=20,
    )
    completed = repo.complete_ingestion_run(
        "lease-takeover", "worker-B", expected_documents=1
    )
    assert completed["status"] == "COMPLETED"
    assert completed["owner_token"] is None
    assert repo.count_documents() == 1
    repo.close()


def test_ingestion_checkpoint_must_advance_exactly_one_line():
    repo = KnowledgeRepository(":memory:")
    _claim_test_run(repo, "lease-checkpoint", "worker-A")

    with pytest.raises(ValueError, match="exactly one line"):
        repo.process_ingestion_record(
            run_id="lease-checkpoint",
            owner_token="worker-A",
            line_number=2,
            record=make_record(),
            chunk_size=100,
            overlap=20,
        )

    run = repo.get_ingestion_run("lease-checkpoint")
    assert run["last_line_number"] == 0
    assert run["records_seen"] == 0
    assert repo.count_documents() == 0
    repo.close()


def test_ingestion_snapshot_rejects_dataset_changed_after_validation(
    tmp_path, monkeypatch
):
    dataset, manifest = make_dataset(tmp_path, [make_record()])
    repo = KnowledgeRepository(":memory:")
    service = KnowledgeIngestionService(repo)

    original_validate = service._validate_manifest

    def validate_then_mutate(*args, **kwargs):
        result = original_validate(*args, **kwargs)
        dataset.write_text(
            dataset.read_text(encoding="utf-8") + "{}\n",
            encoding="utf-8",
        )
        return result

    monkeypatch.setattr(service, "_validate_manifest", validate_then_mutate)

    with pytest.raises(ValueError, match="snapshot"):
        service.ingest_jsonl(dataset, manifest)

    assert repo.count_documents() == 0
    with repo._lock:
        run_count = repo._connection.execute(
            "SELECT COUNT(*) FROM knowledge_ingestion_runs"
        ).fetchone()[0]
    assert run_count == 0
    repo.close()


def test_expired_owner_cannot_fail_run_before_takeover():
    repo = KnowledgeRepository(":memory:")
    _claim_test_run(repo, "lease-expired-fail", "worker-A")

    with repo._lock:
        repo._connection.execute(
            """UPDATE knowledge_ingestion_runs
               SET lease_expires_at = 0 WHERE run_id = ?""",
            ("lease-expired-fail",),
        )

    repo.fail_ingestion_run(
        "lease-expired-fail", "worker-A", "stale worker error"
    )

    run = repo.get_ingestion_run("lease-expired-fail")
    assert run["status"] == "RUNNING"
    assert run["owner_token"] == "worker-A"
    assert run["error"] is None

    repo.close()


def test_legacy_database_schema_is_migrated(tmp_path):
    import sqlite3

    db = tmp_path / "legacy-knowledge.db"
    connection = sqlite3.connect(db)
    connection.execute(
        """
        CREATE TABLE knowledge_ingestion_runs (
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
        )
        """
    )
    connection.commit()
    connection.close()

    repo = KnowledgeRepository(db)
    columns = {
        row["name"]
        for row in repo._connection.execute(
            "PRAGMA table_info(knowledge_ingestion_runs)"
        ).fetchall()
    }

    assert "owner_token" in columns
    assert "lease_expires_at" in columns

    run = _claim_test_run(repo, "legacy-migrated", "worker-A")
    assert run["status"] == "RUNNING"
    assert run["owner_token"] == "worker-A"
    repo.close()


def test_two_repository_connections_cannot_claim_same_run(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    db = tmp_path / "concurrent-knowledge.db"
    repo_a = KnowledgeRepository(db)
    repo_b = KnowledgeRepository(db)
    barrier = Barrier(2)

    def claim(repo, token):
        barrier.wait(timeout=5)
        try:
            _claim_test_run(repo, "concurrent-run", token)
            return ("claimed", token)
        except RuntimeError as error:
            assert "leased by another worker" in str(error)
            return ("rejected", token)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(
            lambda args: claim(*args),
            [(repo_a, "worker-A"), (repo_b, "worker-B")],
        ))

    assert sum(result[0] == "claimed" for result in results) == 1
    assert sum(result[0] == "rejected" for result in results) == 1

    run = repo_a.get_ingestion_run("concurrent-run")
    assert run["status"] == "RUNNING"
    assert run["owner_token"] in {"worker-A", "worker-B"}

    repo_a.close()
    repo_b.close()


@pytest.mark.parametrize("operation", ["process", "renew", "complete", "fail"])
def test_lease_clock_is_checked_after_waiting_for_sqlite_write_lock(
    tmp_path, operation
):
    import sqlite3
    import time
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    db = tmp_path / f"lease-clock-{operation}.db"
    repo_owner = KnowledgeRepository(db)
    repo_worker = KnowledgeRepository(db)
    _claim_test_run(
        repo_owner, f"clock-{operation}", "worker-A", lease_seconds=1
    )

    blocker = sqlite3.connect(db, timeout=5, isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")
    started = Event()

    def delayed_operation():
        started.set()
        if operation == "process":
            return repo_worker.process_ingestion_record(
                run_id=f"clock-{operation}",
                owner_token="worker-A",
                line_number=1,
                record=make_record(),
                chunk_size=100,
                overlap=20,
            )
        if operation == "renew":
            return repo_worker.renew_ingestion_run(
                f"clock-{operation}", "worker-A", lease_seconds=30
            )
        if operation == "complete":
            return repo_worker.complete_ingestion_run(
                f"clock-{operation}", "worker-A", expected_documents=0
            )
        return repo_worker.fail_ingestion_run(
            f"clock-{operation}", "worker-A", "delayed failure"
        )

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(delayed_operation)
            assert started.wait(timeout=3)

            # Keep the SQLite write lock until the original lease expires.
            time.sleep(1.15)
            blocker.commit()

            if operation == "fail":
                future.result(timeout=5)
                run = repo_owner.get_ingestion_run(f"clock-{operation}")
                assert run["status"] == "RUNNING"
                assert run["owner_token"] == "worker-A"
                assert run["error"] is None
            else:
                with pytest.raises(RuntimeError, match="lease"):
                    future.result(timeout=5)

        run = repo_owner.get_ingestion_run(f"clock-{operation}")
        assert run["status"] == "RUNNING"
        assert run["owner_token"] == "worker-A"
        if operation == "process":
            assert run["last_line_number"] == 0
            assert repo_owner.count_documents() == 0
    finally:
        if blocker.in_transaction:
            blocker.rollback()
        blocker.close()
        repo_worker.close()
        repo_owner.close()
