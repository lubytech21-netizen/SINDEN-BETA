from dataclasses import replace
from datetime import datetime, timezone

import pytest

from sinden.agent.orchestration.evidence import (
    ReconciliationEvidence,
    ReconciliationVerdict,
)
from sinden.agent.orchestration.identity import ExecutionIdentity
from sinden.agent.orchestration.journal import (
    ExecutionJournalRecord,
    ExecutionState,
)
from sinden.agent.orchestration.reconciler import (
    ExecutionReconciler,
    InvalidReconciliationEvidence,
    ReconciliationDecision,
)


@pytest.fixture
def identity():
    return ExecutionIdentity(
        trace_id="trace-reconciler",
        iteration=0,
        call_index=0,
        call_id="call-reconciler",
        tool_name="workspace_write",
        args_hash="a" * 64,
    )


@pytest.fixture
def record(identity):
    return ExecutionJournalRecord(
        identity=identity,
        state=ExecutionState.RECONCILING,
        lease_owner="reconciler-test",
        lease_expires_at="2099-01-01T00:00:00+00:00",
        lease_kind="reconciliation",
        fence_token=3,
        side_effect_possible=True,
    )


def make_evidence(identity, verdict=ReconciliationVerdict.COMPLETED, **overrides):
    values = {
        "identity": identity,
        "verdict": verdict,
        "source": "test-resolver",
        "reason": "Verified test evidence.",
        "observed_at": datetime.now(timezone.utc),
        "evidence_ref": "receipt://test/123",
        "evidence_digest": "b" * 64,
        "result_available": verdict is ReconciliationVerdict.COMPLETED,
        "result": {"written": True}
        if verdict is ReconciliationVerdict.COMPLETED
        else None,
    }
    values.update(overrides)
    return ReconciliationEvidence(**values)


class StaticResolver:
    def __init__(self, evidence):
        self.evidence = evidence
        self.calls = 0

    def inspect(self, record):
        self.calls += 1
        return self.evidence


def make_reconciler(evidence):
    resolver = StaticResolver(evidence)
    return ExecutionReconciler({"workspace_write": resolver}), resolver


def test_completed_evidence_produces_completed_decision(identity, record):
    evidence = make_evidence(identity)
    reconciler, resolver = make_reconciler(evidence)

    decision = reconciler.reconcile(record)

    assert isinstance(decision, ReconciliationDecision)
    assert decision.state is ExecutionState.COMPLETED
    assert decision.result == {"written": True}
    assert "sha256=" + "b" * 64 in decision.note
    assert resolver.calls == 1


def test_not_executed_maps_to_failed_not_denied(identity, record):
    evidence = make_evidence(
        identity,
        ReconciliationVerdict.NOT_EXECUTED,
    )
    reconciler, _ = make_reconciler(evidence)

    decision = reconciler.reconcile(record)

    assert decision.state is ExecutionState.FAILED
    assert decision.result is None
    assert decision.state is not ExecutionState.DENIED


def test_rejected_after_effect_maps_to_matching_terminal_state(identity, record):
    evidence = make_evidence(
        identity,
        ReconciliationVerdict.REJECTED_AFTER_EFFECT,
    )
    reconciler, _ = make_reconciler(evidence)

    decision = reconciler.reconcile(record)

    assert decision.state is ExecutionState.REJECTED_AFTER_EFFECT


def test_inconclusive_evidence_preserves_unknown_outcome(identity, record):
    evidence = make_evidence(
        identity,
        ReconciliationVerdict.INCONCLUSIVE,
        evidence_ref=None,
        evidence_digest=None,
        result_available=False,
        result=None,
    )
    reconciler, _ = make_reconciler(evidence)

    assert reconciler.reconcile(record) is None


def test_unknown_tool_has_no_resolver_and_remains_unresolved(record):
    reconciler = ExecutionReconciler({})

    assert reconciler.reconcile(record) is None


def test_identity_mismatch_is_rejected(identity, record):
    other_identity = replace(identity, call_id="different-call")
    evidence = make_evidence(other_identity)
    reconciler, _ = make_reconciler(evidence)

    with pytest.raises(InvalidReconciliationEvidence, match="identity"):
        reconciler.reconcile(record)


@pytest.mark.parametrize(
    "changes",
    [
        {"state": ExecutionState.OUTCOME_UNKNOWN},
        {"lease_kind": "execution"},
        {"lease_owner": None},
        {"lease_expires_at": None},
        {"side_effect_possible": False},
    ],
)
def test_record_without_reconciliation_preconditions_is_rejected(
    identity, record, changes
):
    evidence = make_evidence(identity)
    reconciler, _ = make_reconciler(evidence)

    with pytest.raises(InvalidReconciliationEvidence):
        reconciler.reconcile(replace(record, **changes))


def test_resolver_returning_wrong_type_is_rejected(record):
    class BadResolver:
        def inspect(self, record):
            return {"state": "completed"}

    reconciler = ExecutionReconciler({"workspace_write": BadResolver()})

    with pytest.raises(InvalidReconciliationEvidence, match="ReconciliationEvidence"):
        reconciler.reconcile(record)


def test_resolver_exception_propagates_without_claiming_success(record):
    class FailingResolver:
        def inspect(self, record):
            raise RuntimeError("receipt store unavailable")

    reconciler = ExecutionReconciler({"workspace_write": FailingResolver()})

    with pytest.raises(RuntimeError, match="receipt store unavailable"):
        reconciler.reconcile(record)


def test_resolver_must_be_explicitly_registered():
    with pytest.raises(TypeError, match="inspect"):
        ExecutionReconciler({"workspace_write": object()})


def test_empty_tool_name_is_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        ExecutionReconciler({" ": StaticResolver(None)})


def test_non_mapping_resolver_registry_is_rejected():
    with pytest.raises(TypeError, match="mapping"):
        ExecutionReconciler([])


def test_registered_tools_are_read_only(identity):
    evidence = make_evidence(identity)
    reconciler, _ = make_reconciler(evidence)

    assert reconciler.registered_tools == ("workspace_write",)
    with pytest.raises(TypeError):
        reconciler._resolvers["another_tool"] = object()


def test_decision_rejects_inconclusive_evidence(identity):
    evidence = make_evidence(
        identity,
        ReconciliationVerdict.INCONCLUSIVE,
        evidence_ref=None,
        evidence_digest=None,
        result_available=False,
        result=None,
    )

    with pytest.raises(InvalidReconciliationEvidence):
        ReconciliationDecision(identity=identity, evidence=evidence)


def test_decision_rejects_identity_mismatch(identity):
    other_identity = replace(identity, call_id="different-call")
    evidence = make_evidence(identity)

    with pytest.raises(InvalidReconciliationEvidence):
        ReconciliationDecision(
            identity=other_identity,
            evidence=evidence,
        )
