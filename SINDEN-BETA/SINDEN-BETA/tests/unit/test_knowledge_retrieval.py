from collections.abc import Mapping
import hashlib
from datetime import datetime, timedelta, timezone

import pytest

from sinden.memory import KnowledgeRepository, RetrievalService
from sinden.security import (
    ApprovalManager,
    AuditLogger,
    ExecutionScope,
    OwnerAuthority,
    SecurityGate,
    SecurityPolicy,
)
from sinden.tools import (
    ToolDispatcher,
    ToolExecutor,
    ToolRegistry,
    make_retrieve_context_tool,
)
from sinden.llm import ToolCall, ToolDefinition


def make_record(
    *,
    page="page-1",
    revision="revision-1",
    title="Test document",
    text="alpha beta knowledge retrieval evidence",
    source_dump="dump-a",
    timestamp="2026-01-01T00:00:00Z",
):
    return {
        "title": title,
        "text": text,
        "url": f"https://example.org/wiki/{page}",
        "language": "en",
        "source": "wikipedia",
        "source_dump": source_dump,
        "cleaning_version": "test-v1",
        "page_id": str(page),
        "revision_id": str(revision),
        "revision_timestamp": timestamp,
        "contributor_username": "test-user",
        "contributor_id": "123",
        "attribution_note": "Test attribution",
        "license_note": "CC BY-SA",
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


@pytest.fixture
def repository(tmp_path):
    repo = KnowledgeRepository(tmp_path / "knowledge.db")
    yield repo
    repo.close()


def insert(repo, record, *, chunk_size=1200):
    return repo.add_document(
        record,
        chunk_size=chunk_size,
        overlap=0,
    )


def test_retrieval_ranks_by_term_coverage_and_preserves_provenance(repository):
    complete = make_record(
        page="complete",
        revision="1",
        title="Complete Match",
        text="alpha beta alpha technical retrieval evidence",
        timestamp="2026-01-02T00:00:00Z",
    )
    partial = make_record(
        page="partial",
        revision="2",
        title="Partial Match",
        text="alpha appears here without the other search term",
        timestamp="2026-01-03T00:00:00Z",
    )

    insert(repository, complete)
    insert(repository, partial)

    service = RetrievalService(repository)
    result = service.search("alpha beta", top_k=5)

    assert result["retrieval_method"] == "lexical"
    assert result["result_count"] >= 1
    assert result["results"][0]["title"] == "Complete Match"

    first = result["results"][0]
    assert first["matched_terms"] == ["alpha", "beta"]
    assert first["query_coverage"] == 1.0
    assert first["chunk_id"]
    assert first["document_id"]
    assert first["revision_id"] == "1"
    assert first["source_dump"] == "dump-a"
    assert first["content_sha256"] == complete["sha256"]
    assert first["contributor_username"] == "test-user"
    assert first["content_truncated"] is False


def test_retrieval_deduplicates_chunks_found_by_multiple_terms(repository):
    record = make_record(
        text="alpha beta gamma alpha beta",
    )
    insert(repository, record)

    service = RetrievalService(repository)
    result = service.search("alpha beta", top_k=10)

    chunk_ids = [item["chunk_id"] for item in result["results"]]

    assert len(chunk_ids) == len(set(chunk_ids))
    assert result["result_count"] == 1


def test_retrieval_filters_by_source_dump(repository):
    insert(
        repository,
        make_record(
            page="a",
            source_dump="dump-a",
            text="shared retrieval evidence alpha",
        ),
    )
    insert(
        repository,
        make_record(
            page="b",
            source_dump="dump-b",
            text="shared retrieval evidence beta",
        ),
    )

    service = RetrievalService(repository)
    result = service.search("shared retrieval", source_dump="dump-b")

    assert result["result_count"] == 1
    assert result["results"][0]["source_dump"] == "dump-b"


def test_equal_scores_prefer_newer_revision(repository):
    insert(
        repository,
        make_record(
            page="older",
            revision="1",
            title="Older",
            text="alpha beta evidence",
            timestamp="2025-01-01T00:00:00Z",
        ),
    )
    insert(
        repository,
        make_record(
            page="newer",
            revision="2",
            title="Newer",
            text="alpha beta evidence",
            timestamp="2026-01-01T00:00:00Z",
        ),
    )

    result = RetrievalService(repository).search("alpha beta")

    assert result["results"][0]["title"] == "Newer"


def test_retrieval_enforces_context_character_budget(repository):
    content = "needle " + ("context " * 2000)
    insert(
        repository,
        make_record(text=content),
        chunk_size=20000,
    )

    result = RetrievalService(repository).search("needle", top_k=5)

    assert result["context_chars"] <= RetrievalService.MAX_CONTEXT_CHARS
    assert result["result_count"] == 1
    assert result["results"][0]["content_truncated"] is True
    assert len(result["results"][0]["content"]) == RetrievalService.MAX_CONTEXT_CHARS


@pytest.mark.parametrize(
    "query,top_k",
    [
        ("", 5),
        ("   ", 5),
        ("!!!", 5),
        ("valid query", 0),
        ("valid query", True),
        ("valid query", 11),
    ],
)
def test_retrieval_rejects_invalid_input(repository, query, top_k):
    service = RetrievalService(repository)

    with pytest.raises(ValueError):
        service.search(query, top_k=top_k)


def _plain_json(value):
    if isinstance(value, Mapping):
        return {key: _plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(item) for item in value]
    return value


def build_secure_dispatcher(repository, *, authorized):
    audit = AuditLogger()
    policy = SecurityPolicy(
        allowed_tools=("retrieve_context",),
    )
    authority = OwnerAuthority("owner", audit)

    if authorized:
        authority.grant(
            "owner",
            "read",
            "project",
            datetime.now(timezone.utc) + timedelta(minutes=10),
        )

    gate = SecurityGate(
        policy,
        authority,
        ApprovalManager("owner"),
        audit,
    )

    service = RetrievalService(repository)
    tool = make_retrieve_context_tool(service)

    registry = ToolRegistry(policy)
    registry.register(tool)

    dispatcher = ToolDispatcher(
        ToolExecutor(registry, gate, audit)
    )

    definition = ToolDefinition(
        name=tool.name,
        description=tool.description,
        input_schema=_plain_json(tool.input_schema),
    )

    return dispatcher, service, definition


def make_retrieval_call():
    return ToolCall(
        id="retrieve-call-1",
        name="retrieve_context",
        arguments={
            "query": "alpha beta",
            "top_k": 3,
        },
    )


def test_retrieve_context_is_denied_without_read_grant(repository):
    insert(repository, make_record())

    dispatcher, service, definition = build_secure_dispatcher(
        repository,
        authorized=False,
    )

    calls = []
    original_search = service.search

    def spy_search(*args, **kwargs):
        calls.append((args, kwargs))
        return original_search(*args, **kwargs)

    service.search = spy_search

    result = dispatcher.dispatch(
        make_retrieval_call(),
        offered_tools=(definition,),
        requester_id="agent",
        scope=ExecutionScope("project"),
    )

    assert result.status == "denied"
    assert calls == []


def test_retrieve_context_executes_with_read_grant(repository):
    insert(repository, make_record())

    dispatcher, _, definition = build_secure_dispatcher(
        repository,
        authorized=True,
    )

    result = dispatcher.dispatch(
        make_retrieval_call(),
        offered_tools=(definition,),
        requester_id="agent",
        scope=ExecutionScope("project"),
    )

    assert result.succeeded
    assert result.call_id == "retrieve-call-1"
    assert result.tool_name == "retrieve_context"
    assert result.output["retrieval_method"] == "lexical"
    assert result.output["result_count"] >= 1
    assert result.output["results"][0]["title"] == "Test document"
