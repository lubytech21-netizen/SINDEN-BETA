"""In-memory knowledge graph storage."""

from dataclasses import dataclass, field
from threading import RLock
from typing import Any


@dataclass(frozen=True)
class GraphNode:
    node_id: str
    label: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GraphEdge:
    source_id: str
    target_id: str
    relation: str
    properties: dict[str, Any] = field(default_factory=dict)


class InMemoryGraphStore:
    def __init__(self) -> None:
        self._nodes: dict[str, GraphNode] = {}
        self._edges: dict[tuple[str, str, str], GraphEdge] = {}
        self._lock = RLock()

    def add_node(
        self,
        node_id: str,
        label: str,
        properties: dict[str, Any] | None = None,
    ) -> GraphNode:
        if not node_id or not label:
            raise ValueError("node_id and label are required.")
        node = GraphNode(node_id, label, dict(properties or {}))
        with self._lock:
            self._nodes[node_id] = node
        return node

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        relation: str,
        properties: dict[str, Any] | None = None,
    ) -> GraphEdge:
        if not relation:
            raise ValueError("relation is required.")
        edge = GraphEdge(
            source_id, target_id, relation, dict(properties or {})
        )
        key = (source_id, target_id, relation)
        with self._lock:
            if source_id not in self._nodes or target_id not in self._nodes:
                raise KeyError("Both graph nodes must exist before adding an edge.")
            self._edges[key] = edge
        return edge

    def get_node(self, node_id: str) -> GraphNode | None:
        with self._lock:
            return self._nodes.get(node_id)

    def neighbors(
        self,
        node_id: str,
        *,
        direction: str = "outgoing",
    ) -> list[GraphNode]:
        if direction not in {"outgoing", "incoming", "both"}:
            raise ValueError("direction must be outgoing, incoming, or both.")

        with self._lock:
            if node_id not in self._nodes:
                return []

            neighbor_ids = set()
            for edge in self._edges.values():
                if direction in {"outgoing", "both"} and edge.source_id == node_id:
                    neighbor_ids.add(edge.target_id)
                if direction in {"incoming", "both"} and edge.target_id == node_id:
                    neighbor_ids.add(edge.source_id)

            return [
                self._nodes[item_id]
                for item_id in sorted(neighbor_ids)
            ]

    def edges(self) -> list[GraphEdge]:
        with self._lock:
            return list(self._edges.values())

    def remove_node(self, node_id: str) -> bool:
        with self._lock:
            if self._nodes.pop(node_id, None) is None:
                return False
            self._edges = {
                key: edge for key, edge in self._edges.items()
                if edge.source_id != node_id and edge.target_id != node_id
            }
            return True
