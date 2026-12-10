from types import SimpleNamespace

import pytest

from sinden_beta import store


class FakeCollection:
    def __init__(self, fail=False):
        self.fail = fail
        self.index_calls = []

    def create_index(self, spec):
        if self.fail:
            raise RuntimeError("simulated index failure")
        self.index_calls.append(spec)


class FakeDatabase:
    def __init__(self, name="sinden_test", fail_index=False):
        self.name = name
        self.memories = FakeCollection(fail_index)
        self.conversations = FakeCollection()
        self.agent_states = FakeCollection()


class FakeClient:
    def __init__(self, database=None, fail_ping=False):
        self.database = database or FakeDatabase()
        self.fail_ping = fail_ping
        self.closed = False
        self.admin = SimpleNamespace(command=self.command)

    def command(self, name):
        if self.fail_ping:
            raise RuntimeError("simulated ping failure")
        assert name == "ping"

    def __getitem__(self, name):
        self.database.name = name
        return self.database

    def close(self):
        self.closed = True


def test_connect_replaces_and_closes_old_client(monkeypatch):
    old_client = FakeClient()
    old_db = old_client.database
    new_client = FakeClient()

    monkeypatch.setattr(store, "_client", old_client)
    monkeypatch.setattr(store, "_db", old_db)
    monkeypatch.setenv("MONGODB_URI", "mongodb://test")
    monkeypatch.setenv("MONGODB_DATABASE", "sinden_test")
    monkeypatch.setattr(store, "MongoClient", lambda *args, **kwargs: new_client)

    assert store.connect_mongodb() is True
    assert store._client is new_client
    assert store._db is new_client.database
    assert old_client.closed is True
    assert new_client.closed is False


@pytest.mark.parametrize("failure", ["ping", "index"])
def test_failed_connection_closes_new_client_and_preserves_old(
    monkeypatch,
    failure,
):
    old_client = FakeClient()
    old_db = old_client.database
    new_client = FakeClient(
        fail_ping=(failure == "ping"),
        database=FakeDatabase(fail_index=(failure == "index")),
    )

    monkeypatch.setattr(store, "_client", old_client)
    monkeypatch.setattr(store, "_db", old_db)
    monkeypatch.setenv("MONGODB_URI", "mongodb://test")
    monkeypatch.setattr(store, "MongoClient", lambda *args, **kwargs: new_client)

    with pytest.raises(RuntimeError):
        store.connect_mongodb()

    assert store._client is old_client
    assert store._db is old_db
    assert old_client.closed is False
    assert new_client.closed is True


def test_missing_uri_does_not_create_client(monkeypatch):
    old_client = FakeClient()
    old_db = old_client.database

    monkeypatch.setattr(store, "_client", old_client)
    monkeypatch.setattr(store, "_db", old_db)
    monkeypatch.delenv("MONGODB_URI", raising=False)

    def forbidden_client(*args, **kwargs):
        pytest.fail("MongoClient must not be created without a URI.")

    monkeypatch.setattr(store, "MongoClient", forbidden_client)

    assert store.connect_mongodb() is False
    assert store._client is old_client
    assert store._db is old_db
    assert old_client.closed is False


def test_close_mongodb_is_idempotent(monkeypatch):
    client = FakeClient()
    database = client.database

    monkeypatch.setattr(store, "_client", client)
    monkeypatch.setattr(store, "_db", database)

    store.close_mongodb()

    assert client.closed is True
    assert store._client is None
    assert store._db is None

    # A second shutdown must be safe.
    store.close_mongodb()

    assert store._client is None
    assert store._db is None


def test_close_mongodb_clears_references_if_client_close_fails(
    monkeypatch,
):
    client = FakeClient()
    database = client.database

    def failing_close():
        raise RuntimeError("simulated close failure")

    monkeypatch.setattr(client, "close", failing_close)
    monkeypatch.setattr(store, "_client", client)
    monkeypatch.setattr(store, "_db", database)

    with pytest.raises(RuntimeError, match="simulated close failure"):
        store.close_mongodb()

    assert store._client is None
    assert store._db is None

    # A repeated shutdown must not reuse the failed client.
    store.close_mongodb()
