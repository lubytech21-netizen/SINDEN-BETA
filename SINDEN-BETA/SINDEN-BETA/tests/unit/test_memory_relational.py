import pytest

from sinden.memory.store.relational import RelationalMemoryStore


def test_relational_store_persists_and_searches(tmp_path):
    database = tmp_path / "memory.db"
    store = RelationalMemoryStore(database)
    memory_id = store.add("facts", "SINDEN is independent", {"source": "test"})
    assert store.get(memory_id)["content"] == "SINDEN is independent"
    assert len(store.search("independent", namespace="facts")) == 1
    store.close()

    reopened = RelationalMemoryStore(database)
    assert reopened.get(memory_id)["metadata"] == {"source": "test"}
    reopened.close()


def test_relational_store_delete(tmp_path):
    store = RelationalMemoryStore(tmp_path / "memory.db")
    memory_id = store.add("notes", "temporary")
    assert store.delete(memory_id) is True
    assert store.delete(memory_id) is False
    store.close()


def test_relational_store_rejects_non_json_metadata(tmp_path):
    store = RelationalMemoryStore(tmp_path / "memory.db")
    with pytest.raises(TypeError):
        store.add("notes", "bad metadata", {"value": object()})
    store.close()
