import pytest

from sinden.memory.store.graph import InMemoryGraphStore


def test_graph_adds_nodes_and_edges():
    graph = InMemoryGraphStore()
    graph.add_node("a", "Person")
    graph.add_node("b", "Project")
    graph.add_edge("a", "b", "works_on")
    assert graph.neighbors("a")[0].node_id == "b"
    assert graph.neighbors("b", direction="incoming")[0].node_id == "a"


def test_graph_requires_existing_nodes():
    graph = InMemoryGraphStore()
    with pytest.raises(KeyError):
        graph.add_edge("a", "b", "related_to")


def test_graph_removing_node_removes_edges():
    graph = InMemoryGraphStore()
    graph.add_node("a", "A")
    graph.add_node("b", "B")
    graph.add_edge("a", "b", "link")
    assert graph.remove_node("a") is True
    assert graph.edges() == []
    assert graph.get_node("a") is None


def test_graph_rejects_invalid_direction():
    graph = InMemoryGraphStore()
    with pytest.raises(ValueError):
        graph.neighbors("missing", direction="sideways")
