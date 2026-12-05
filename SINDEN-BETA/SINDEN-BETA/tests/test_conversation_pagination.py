from datetime import datetime, timedelta, timezone

import pytest
from bson import ObjectId
from pymongo import ASCENDING, DESCENDING

from sinden_beta import store


class FakeCursor:
    def __init__(self, documents):
        self.documents = list(documents)

    def sort(self, fields):
        for field, direction in reversed(fields):
            self.documents.sort(
                key=lambda doc: doc[field],
                reverse=direction == DESCENDING,
            )
        return self

    def limit(self, count):
        self.documents = self.documents[:count]
        return self

    def __iter__(self):
        return iter(self.documents)


class FakeCollection:
    def __init__(self, documents):
        self.documents = documents

    def matches(self, doc, query):
        for key, value in query.items():
            if key == "$or":
                if not any(self.matches(doc, item) for item in value):
                    return False
            elif isinstance(value, dict):
                for operator, expected in value.items():
                    if operator == "$lt" and not doc[key] < expected:
                        return False
            elif doc.get(key) != value:
                return False
        return True

    def find(self, query):
        return FakeCursor([
            doc for doc in self.documents
            if self.matches(doc, query)
        ])

    def find_one(self, query):
        return next(
            (
                doc for doc in self.documents
                if self.matches(doc, query)
            ),
            None,
        )


class FakeDatabase:
    def __init__(self, documents):
        self.conversations = FakeCollection(documents)


@pytest.fixture
def pagination_db(monkeypatch):
    now = datetime.now(timezone.utc)
    documents = [
        {
            "_id": ObjectId(),
            "session_id": "session-1",
            "user_id": "user-A",
            "role": "user",
            "content": f"Message {i}",
            "created_at": now + timedelta(seconds=i),
        }
        for i in range(1, 4)
    ]
    documents.append({
        "_id": ObjectId(),
        "session_id": "session-1",
        "user_id": "user-B",
        "role": "user",
        "content": "Private B",
        "created_at": now + timedelta(seconds=4),
    })

    monkeypatch.setattr(
        store,
        "_db",
        FakeDatabase(documents),
    )
    return documents


def test_conversation_pages_are_chronological(pagination_db):
    first = store.get_conversation_page(
        "session-1", "user-A", limit=2
    )

    assert [item["content"] for item in first["items"]] == [
        "Message 2",
        "Message 3",
    ]
    assert first["has_more"] is True
    assert first["next_cursor"] == first["items"][0]["id"]

    second = store.get_conversation_page(
        "session-1",
        "user-A",
        limit=2,
        before_id=first["next_cursor"],
    )

    assert [item["content"] for item in second["items"]] == [
        "Message 1",
    ]
    assert second["has_more"] is False
    assert second["next_cursor"] is None


def test_pagination_rejects_cursor_from_another_user(pagination_db):
    other_user_cursor = str(pagination_db[3]["_id"])

    with pytest.raises(ValueError, match="cursor not found"):
        store.get_conversation_page(
            "session-1",
            "user-A",
            before_id=other_user_cursor,
        )


def test_pagination_rejects_invalid_cursor():
    with pytest.raises(ValueError, match="Invalid conversation cursor"):
        store.get_conversation_page(
            "session-1",
            "user-A",
            before_id="not-an-object-id",
        )
