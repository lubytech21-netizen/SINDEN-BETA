from datetime import datetime, timezone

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

    def find(self, query):
        self.last_query = query
        matched = [
            doc for doc in self.documents
            if all(doc.get(key) == value for key, value in query.items())
        ]
        return FakeCursor(matched)


class FakeDatabase:
    def __init__(self, documents):
        self.conversations = FakeCollection(documents)


def test_conversation_isolated_by_user(monkeypatch):
    now = datetime.now(timezone.utc)
    documents = [
        {
            "_id": "message-A",
            "session_id": "session-1",
            "user_id": "user-A",
            "role": "user",
            "content": "Private A",
            "created_at": now,
        },
        {
            "_id": "message-B",
            "session_id": "session-1",
            "user_id": "user-B",
            "role": "user",
            "content": "Private B",
            "created_at": now,
        },
    ]

    fake_db = FakeDatabase(documents)
    monkeypatch.setattr(store, "_db", fake_db)

    result = store.get_conversation("session-1", "user-A")

    assert len(result) == 1
    assert result[0]["content"] == "Private A"
    assert fake_db.conversations.last_query == {
        "session_id": "session-1",
        "user_id": "user-A",
    }


def test_conversation_requires_owner_uid():
    try:
        store.get_conversation("session-1", "")
    except ValueError:
        pass
    else:
        raise AssertionError("Missing owner UID must be rejected.")
