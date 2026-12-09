import pytest

from sinden.memory.store.vector import InMemoryVectorStore


def test_vector_search_ranks_by_cosine_similarity():
    store = InMemoryVectorStore()
    store.add("a", [1, 0], {"label": "x"})
    store.add("b", [0, 1], {"label": "y"})
    matches = store.search([0.9, 0.1], top_k=2)
    assert matches[0].item_id == "a"
    assert matches[0].score > matches[1].score


def test_vector_store_rejects_dimension_mismatch():
    store = InMemoryVectorStore()
    store.add("a", [1, 2])
    with pytest.raises(ValueError):
        store.add("b", [1, 2, 3])


def test_vector_store_rejects_invalid_values():
    store = InMemoryVectorStore()
    with pytest.raises(ValueError):
        store.add("bad", [float("nan")])


def test_vector_store_delete():
    store = InMemoryVectorStore()
    store.add("a", [1, 0])
    assert store.delete("a") is True
    assert len(store) == 0
