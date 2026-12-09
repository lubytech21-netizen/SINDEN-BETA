"""Deterministic evidence evaluation.

This module evaluates structured evidence. It does not claim
language-model-level reasoning or infer facts that are not supplied.
"""

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class EvidenceReport:
    sufficient: bool
    required: tuple[str, ...]
    available: tuple[str, ...]
    missing: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sufficient": self.sufficient,
            "required": list(self.required),
            "available": list(self.available),
            "missing": list(self.missing),
        }


class ReasoningEngine:
    """Checks whether required structured evidence is present."""

    def assess(
        self,
        required_evidence: list[str],
        available_evidence: Mapping[str, Any],
    ) -> EvidenceReport:
        if not isinstance(available_evidence, Mapping):
            raise TypeError("available_evidence must be a mapping.")

        required = tuple(dict.fromkeys(required_evidence))
        if any(not isinstance(item, str) or not item for item in required):
            raise ValueError("Evidence keys must be non-empty strings.")

        available = tuple(
            key for key, value in available_evidence.items()
            if value is not None
        )
        available_set = set(available)
        missing = tuple(key for key in required if key not in available_set)

        return EvidenceReport(
            sufficient=not missing,
            required=required,
            available=available,
            missing=missing,
        )
