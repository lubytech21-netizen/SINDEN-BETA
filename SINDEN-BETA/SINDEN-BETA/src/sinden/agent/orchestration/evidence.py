"""Typed evidence contracts for execution reconciliation."""

from dataclasses import dataclass
import json
from datetime import datetime
from enum import Enum
import re
from typing import Protocol, runtime_checkable

from .identity import ExecutionIdentity
from .journal import ExecutionJournalRecord


_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _freeze_evidence_result(value):
    """Recursively freeze validated JSON-compatible result data."""
    from types import MappingProxyType

    if isinstance(value, dict):
        return MappingProxyType({
            key: _freeze_evidence_result(item)
            for key, item in value.items()
        })

    if isinstance(value, (list, tuple)):
        return tuple(_freeze_evidence_result(item) for item in value)

    return value


def _thaw_evidence_result(value):
    """Return frozen evidence data as ordinary JSON-compatible containers."""
    from collections.abc import Mapping

    if isinstance(value, Mapping):
        return {
            key: _thaw_evidence_result(item)
            for key, item in value.items()
        }

    if isinstance(value, tuple):
        return [_thaw_evidence_result(item) for item in value]

    return value


class ReconciliationVerdict(str, Enum):
    """What a trusted resolver can establish about an execution."""

    COMPLETED = "completed"
    NOT_EXECUTED = "not_executed"
    REJECTED_AFTER_EFFECT = "rejected_after_effect"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class ReconciliationEvidence:
    """Immutable evidence returned by a trusted tool-specific resolver.

    This object is a report, not proof of trust by itself. The reconciler
    must trust the resolver through its configured dependency boundary and
    independently validate the evidence before changing journal state.
    """

    identity: ExecutionIdentity
    verdict: ReconciliationVerdict
    source: str
    reason: str
    observed_at: datetime
    evidence_ref: str | None = None
    evidence_digest: str | None = None
    result_available: bool = False
    result: object = None

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ExecutionIdentity):
            raise TypeError("identity must be an ExecutionIdentity.")

        if not isinstance(self.verdict, ReconciliationVerdict):
            raise TypeError("verdict must be a ReconciliationVerdict.")

        for field_name in ("source", "reason"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")

        if not isinstance(self.observed_at, datetime):
            raise TypeError("observed_at must be a datetime.")

        if (
            self.observed_at.tzinfo is None
            or self.observed_at.utcoffset() is None
        ):
            raise ValueError("observed_at must be timezone-aware.")

        if self.evidence_ref is not None:
            if (
                not isinstance(self.evidence_ref, str)
                or not self.evidence_ref.strip()
            ):
                raise ValueError(
                    "evidence_ref must be a non-empty string or None."
                )

        if self.evidence_digest is not None:
            if not isinstance(self.evidence_digest, str):
                raise TypeError("evidence_digest must be a string or None.")
            if not _SHA256_PATTERN.fullmatch(self.evidence_digest):
                raise ValueError(
                    "evidence_digest must be a lowercase SHA-256 digest."
                )

        if not isinstance(self.result_available, bool):
            raise TypeError("result_available must be a boolean.")

        if self.verdict is ReconciliationVerdict.COMPLETED:
            if not self.result_available:
                raise ValueError(
                    "COMPLETED evidence requires an available result."
                )

        if not self.result_available and self.result is not None:
            raise ValueError(
                "result must be None when result_available is False."
            )

        if self.result_available:
            try:
                json.dumps(
                    self.result,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Evidence result must contain JSON-compatible data."
                ) from exc

            object.__setattr__(
                self,
                "result",
                _freeze_evidence_result(self.result),
            )

        if self.verdict is ReconciliationVerdict.NOT_EXECUTED:
            if self.result_available:
                raise ValueError(
                    "NOT_EXECUTED evidence cannot contain an execution result."
                )

        conclusive = self.verdict is not ReconciliationVerdict.INCONCLUSIVE
        if conclusive and (
            self.evidence_ref is None or self.evidence_digest is None
        ):
            raise ValueError(
                "Conclusive evidence requires evidence_ref and evidence_digest."
            )

    def thaw_result(self) -> object:
        """Return a detached, JSON-compatible copy of the evidence result."""
        return _thaw_evidence_result(self.result)


@runtime_checkable
class ToolReconciliationResolver(Protocol):
    """Trusted, tool-specific evidence provider.

    Implementations inspect external state or durable operation receipts.
    They must not execute or replay the tool handler and must not mutate
    the execution journal.
    """

    def inspect(
        self,
        record: ExecutionJournalRecord,
    ) -> ReconciliationEvidence:
        """Return evidence bound to the exact execution identity."""
        ...
