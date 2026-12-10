"""Vector similarity index using caller-supplied embeddings."""

import math
from dataclasses import dataclass
from threading import RLock
from typing import Sequence


@dataclass(frozen=True)
class VectorMatch:
    item_id: str
    score: float
    metadata: dict


class InMemoryVectorStore:
    """Cosine-similarity index. This class does not generate embeddings."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[tuple[float, ...], dict]] = {}
        self._dimension: int | None = None
        self._lock = RLock()

    @staticmethod
    def _vector(values: Sequence[float]) -> tuple[float, ...]:
        vector = tuple(float(value) for value in values)
        if not vector:
            raise ValueError("Embedding cannot be empty.")
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Embedding values must be finite.")
        return vector

    def add(
        self,
        item_id: str,
        embedding: Sequence[float],
        metadata: dict | None = None,
    ) -> None:
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("item_id must be a non-empty string.")
        vector = self._vector(embedding)
        metadata = dict(metadata or {})

        with self._lock:
            if self._dimension is not None and len(vector) != self._dimension:
                raise ValueError("Embedding dimension mismatch.")
            if self._dimension is None:
                self._dimension = len(vector)
            self._items[item_id] = (vector, metadata)

    def search(
        self,
        embedding: Sequence[float],
        *,
        top_k: int = 5,
    ) -> list[VectorMatch]:
        if top_k < 0:
            raise ValueError("top_k cannot be negative.")
        if top_k == 0:
            return []

        query = self._vector(embedding)
        with self._lock:
            if self._dimension is not None and len(query) != self._dimension:
                raise ValueError("Query embedding dimension mismatch.")
            items = list(self._items.items())

        query_norm = math.sqrt(sum(value * value for value in query))
        matches = []

        for item_id, (vector, metadata) in items:
            vector_norm = math.sqrt(sum(value * value for value in vector))
            denominator = query_norm * vector_norm
            score = (
                sum(a * b for a, b in zip(query, vector)) / denominator
                if denominator else 0.0
            )
            matches.append(VectorMatch(item_id, score, dict(metadata)))

        matches.sort(key=lambda match: match.score, reverse=True)
        return matches[:top_k]

    def delete(self, item_id: str) -> bool:
        with self._lock:
            removed = self._items.pop(item_id, None) is not None
            if not self._items:
                self._dimension = None
            return removed

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)
