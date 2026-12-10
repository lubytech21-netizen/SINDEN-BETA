"""Evidence-driven reconciliation for uncertain tool executions."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .evidence import (
    ReconciliationEvidence,
    ReconciliationVerdict,
    ToolReconciliationResolver,
)
from .journal import ExecutionJournalRecord, ExecutionState


class InvalidReconciliationEvidence(ValueError):
    """Evidence cannot safely resolve the supplied journal record."""


@dataclass(frozen=True)
class ReconciliationDecision:
    """A terminal decision derived only from identity-bound evidence."""

    identity: Any
    evidence: ReconciliationEvidence

    def __post_init__(self) -> None:
        from .identity import ExecutionIdentity

        if not isinstance(self.identity, ExecutionIdentity):
            raise TypeError("identity must be an ExecutionIdentity.")
        if not isinstance(self.evidence, ReconciliationEvidence):
            raise TypeError("evidence must be ReconciliationEvidence.")
        if self.identity != self.evidence.identity:
            raise InvalidReconciliationEvidence(
                "Decision identity does not match its evidence."
            )
        if self.evidence.verdict is ReconciliationVerdict.INCONCLUSIVE:
            raise InvalidReconciliationEvidence(
                "Inconclusive evidence cannot produce a terminal decision."
            )
        if not self.evidence.evidence_ref or not self.evidence.evidence_digest:
            raise InvalidReconciliationEvidence(
                "Terminal decisions require referenced, digested evidence."
            )

    @property
    def state(self) -> ExecutionState:
        mapping = {
            ReconciliationVerdict.COMPLETED: ExecutionState.COMPLETED,
            ReconciliationVerdict.NOT_EXECUTED: ExecutionState.FAILED,
            ReconciliationVerdict.REJECTED_AFTER_EFFECT: (
                ExecutionState.REJECTED_AFTER_EFFECT
            ),
        }
        try:
            return mapping[self.evidence.verdict]
        except KeyError as exc:
            raise InvalidReconciliationEvidence(
                "Unsupported terminal evidence verdict."
            ) from exc

    @property
    def result(self) -> Any:
        if self.evidence.result_available:
            return self.evidence.thaw_result()
        return None

    @property
    def note(self) -> str:
        return (
            f"Reconciled by {self.evidence.source}: {self.evidence.reason} "
            f"[evidence_ref={self.evidence.evidence_ref}; "
            f"sha256={self.evidence.evidence_digest}]"
        )


class ExecutionReconciler:
    """Inspect uncertain executions using explicitly trusted resolvers.

    This component never dispatches tools and never mutates the journal.
    A returned decision must still be committed through the journal's
    fenced reconciliation API.
    """

    def __init__(
        self,
        resolvers: Mapping[str, ToolReconciliationResolver],
    ) -> None:
        if not isinstance(resolvers, Mapping):
            raise TypeError("resolvers must be a mapping.")

        trusted = {}
        for tool_name, resolver in resolvers.items():
            if not isinstance(tool_name, str) or not tool_name.strip():
                raise ValueError("Resolver tool names must be non-empty strings.")
            inspect = getattr(resolver, "inspect", None)
            if not callable(inspect):
                raise TypeError(
                    f"Resolver for {tool_name!r} must provide callable inspect()."
                )
            trusted[tool_name] = resolver

        self._resolvers = MappingProxyType(trusted)

    @property
    def registered_tools(self) -> tuple[str, ...]:
        return tuple(self._resolvers)

    def reconcile(
        self,
        record: ExecutionJournalRecord,
    ) -> ReconciliationDecision | None:
        """Return a terminal decision only when trusted evidence is conclusive.

        None means the outcome remains unknown. Resolver exceptions and
        malformed evidence propagate to the caller, which must preserve
        uncertainty and release or expire its lease.
        """
        if not isinstance(record, ExecutionJournalRecord):
            raise TypeError("record must be an ExecutionJournalRecord.")

        if record.state is not ExecutionState.RECONCILING:
            raise InvalidReconciliationEvidence(
                "Record must hold the RECONCILING state."
            )

        if record.lease_kind != "reconciliation":
            raise InvalidReconciliationEvidence(
                "Record must hold a reconciliation lease."
            )

        if not record.lease_owner or not record.lease_expires_at:
            raise InvalidReconciliationEvidence(
                "Record must have an active reconciliation lease."
            )

        if not record.side_effect_possible:
            raise InvalidReconciliationEvidence(
                "Record does not indicate that a side effect was possible."
            )

        resolver = self._resolvers.get(record.identity.tool_name)
        if resolver is None:
            return None

        evidence = resolver.inspect(record)

        if not isinstance(evidence, ReconciliationEvidence):
            raise InvalidReconciliationEvidence(
                "Resolver must return ReconciliationEvidence."
            )

        if evidence.identity != record.identity:
            raise InvalidReconciliationEvidence(
                "Evidence identity does not match the journal record."
            )

        if evidence.verdict is ReconciliationVerdict.INCONCLUSIVE:
            return None

        # Recheck critical invariants at the trust boundary. The evidence
        # dataclass validates these too, but the reconciler owns the decision.
        if not evidence.evidence_ref or not evidence.evidence_digest:
            raise InvalidReconciliationEvidence(
                "Conclusive evidence requires a reference and digest."
            )

        return ReconciliationDecision(
            identity=record.identity,
            evidence=evidence,
        )
