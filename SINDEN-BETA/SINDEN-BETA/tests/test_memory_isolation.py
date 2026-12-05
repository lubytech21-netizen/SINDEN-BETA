from datetime import datetime, timezone

import pytest
from sinden_beta import store


class FakeCursor:
    def __init__(self, documents):
        self.documents = documents

    def sort(self, *args):
        return self

    def limit(self, count):
        self.documents = self.documents[:count]
        return self

    def __iter__(self):
        return iter(self.documents)


class FakeCollection:
    def __init__(self, documents):
        self.documents = documents
        self.last_query = None

    def find(self, query, projection=None):
        self.last_query = query
        matched = [
            doc for doc in self.documents
            if all(doc.get(k) == v for k, v in query.items())
        ]
        return FakeCursor(matched)


class FakeDatabase:
    def __init__(self, documents):
        self.memories = FakeCollection(documents)


def test_user_only_reads_own_memories(monkeypatch):
    now = datetime.now(timezone.utc)
    documents = [
        {
            "_id": "memory-A",
            "user_id": "user-A",
            "content": "Private memory A",
            "kind": "note",
            "metadata": {},
            "created_at": now,
        },
        {
            "_id": "memory-B",
            "user_id": "user-B",
            "content": "Private memory B",
            "kind": "note",
            "metadata": {},
            "created_at": now,
        },
    ]

    fake_db = FakeDatabase(documents)
    monkeypatch.setattr(store, "_db", fake_db)

    result = store.get_memories("user-A")

    assert len(result) == 1
    assert result[0]["content"] == "Private memory A"
    assert fake_db.memories.last_query == {"user_id": "user-A"}


@pytest.mark.parametrize("user_id", ["", " ", None])
def test_save_memory_rejects_empty_uid(monkeypatch, user_id):
    with pytest.raises(ValueError, match="Memory owner UID is required"):
        store.save_memory(user_id, "Test memory")


def test_search_memories_returns_relevant_owned_memories(monkeypatch):
    now = datetime.now(timezone.utc)
    documents = [
        {
            "_id": "memory-A",
            "user_id": "user-A",
            "content": "SINDEN uses MongoDB for persistent memory",
            "kind": "project",
            "metadata": {},
            "created_at": now,
        },
        {
            "_id": "memory-B",
            "user_id": "user-A",
            "content": "Music production and hip hop",
            "kind": "note",
            "metadata": {},
            "created_at": now,
        },
        {
            "_id": "memory-C",
            "user_id": "user-B",
            "content": "SINDEN MongoDB private information",
            "kind": "note",
            "metadata": {},
            "created_at": now,
        },
    ]

    fake_db = FakeDatabase(documents)
    monkeypatch.setattr(store, "_db", fake_db)

    result = store.search_memories("user-A", "SINDEN MongoDB")

    assert len(result) == 1
    assert result[0]["id"] == "memory-A"
    assert result[0]["relevance"] == 2
    assert fake_db.memories.last_query == {"user_id": "user-A"}


def test_search_memories_rejects_empty_query(monkeypatch):
    with pytest.raises(ValueError, match="Memory search query is required"):
        store.search_memories("user-A", "   ")


def test_search_memories_rejects_empty_user_id(monkeypatch):
    with pytest.raises(ValueError, match="Memory owner UID is required"):
        store.search_memories("", "SINDEN")
