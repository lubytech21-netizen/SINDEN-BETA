from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

import pytest

from sinden.agent.orchestration.evidence import (
    ReconciliationEvidence,
    ReconciliationVerdict,
    ToolReconciliationResolver,
)
from sinden.agent.orchestration.identity import ExecutionIdentity
from sinden.agent.orchestration.journal import (
    ExecutionJournalRecord,
    ExecutionState,
)


@pytest.fixture
def identity():
    return ExecutionIdentity(
        trace_id="trace-evidence",
        iteration=0,
        call_index=0,
        call_id="call-evidence",
        tool_name="workspace_write",
        args_hash="a" * 64,
    )


@pytest.fixture
def evidence_fields(identity):
    return {
        "identity": identity,
        "verdict": ReconciliationVerdict.COMPLETED,
        "source": "trusted-test-resolver",
        "reason": "Verified durable operation receipt.",
        "observed_at": datetime.now(timezone.utc),
        "evidence_ref": "receipt://operation/123",
        "evidence_digest": "b" * 64,
        "result_available": True,
        "result": {"written": True},
    }


def make_evidence(**overrides):
    values = {
        "identity": ExecutionIdentity(
            trace_id="trace-evidence",
            iteration=0,
            call_index=0,
            call_id="call-evidence",
            tool_name="workspace_write",
            args_hash="a" * 64,
        ),
        "verdict": ReconciliationVerdict.COMPLETED,
        "source": "trusted-test-resolver",
        "reason": "Verified durable operation receipt.",
        "observed_at": datetime.now(timezone.utc),
        "evidence_ref": "receipt://operation/123",
        "evidence_digest": "b" * 64,
        "result_available": True,
        "result": {"written": True},
    }
    values.update(overrides)
    return ReconciliationEvidence(**values)


@pytest.mark.parametrize(
    "verdict",
    [
        ReconciliationVerdict.COMPLETED,
        ReconciliationVerdict.NOT_EXECUTED,
        ReconciliationVerdict.REJECTED_AFTER_EFFECT,
        ReconciliationVerdict.INCONCLUSIVE,
    ],
)
def test_all_reconciliation_verdicts_are_supported(verdict):
    fields = {
        "verdict": verdict,
        "result_available": verdict is ReconciliationVerdict.COMPLETED,
        "result": None,
    }

    if verdict is ReconciliationVerdict.INCONCLUSIVE:
        fields.update(evidence_ref=None, evidence_digest=None)

    evidence = make_evidence(**fields)

    assert evidence.verdict is verdict


def test_completed_accepts_explicit_none_result():
    evidence = make_evidence(
        result_available=True,
        result=None,
    )

    assert evidence.verdict is ReconciliationVerdict.COMPLETED
    assert evidence.result_available is True
    assert evidence.result is None


def test_completed_rejects_missing_result():
    with pytest.raises(ValueError, match="available result"):
        make_evidence(
            result_available=False,
            result=None,
        )


def test_not_executed_rejects_execution_result():
    with pytest.raises(ValueError, match="cannot contain"):
        make_evidence(
            verdict=ReconciliationVerdict.NOT_EXECUTED,
            result_available=True,
            result={"written": True},
        )


def test_unavailable_result_must_be_none():
    with pytest.raises(ValueError, match="when result_available is False"):
        make_evidence(
            verdict=ReconciliationVerdict.INCONCLUSIVE,
            result_available=False,
            result={"written": True},
        )


def test_result_must_be_json_serializable():
    with pytest.raises(ValueError, match="JSON-compatible"):
        make_evidence(result={"value": object()})


def test_non_finite_result_number_is_rejected():
    with pytest.raises(ValueError, match="JSON-compatible"):
        make_evidence(result={"value": float("nan")})


def test_conclusive_evidence_requires_reference_and_digest():
    with pytest.raises(ValueError, match="requires evidence_ref"):
        make_evidence(evidence_ref=None)


def test_inconclusive_evidence_can_omit_reference_and_digest():
    evidence = make_evidence(
        verdict=ReconciliationVerdict.INCONCLUSIVE,
        result_available=False,
        result=None,
        evidence_ref=None,
        evidence_digest=None,
    )

    assert evidence.verdict is ReconciliationVerdict.INCONCLUSIVE


@pytest.mark.parametrize(
    "digest",
    ["invalid", "A" * 64, "a" * 63, "g" * 64],
)
def test_invalid_evidence_digest_is_rejected(digest):
    with pytest.raises(ValueError):
        make_evidence(evidence_digest=digest)


def test_timezone_naive_observation_is_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        make_evidence(observed_at=datetime(2026, 1, 1))


@pytest.mark.parametrize("field", ["source", "reason"])
def test_empty_evidence_text_is_rejected(field):
    with pytest.raises(ValueError, match="non-empty"):
        make_evidence(**{field: "  "})


def test_wrong_identity_type_is_rejected():
    with pytest.raises(TypeError, match="ExecutionIdentity"):
        make_evidence(identity="not-an-identity")


def test_wrong_verdict_type_is_rejected():
    with pytest.raises(TypeError, match="ReconciliationVerdict"):
        make_evidence(verdict="completed")


def test_result_available_must_be_boolean():
    with pytest.raises(TypeError, match="boolean"):
        make_evidence(result_available=1)


def test_evidence_dataclass_is_frozen():
    evidence = make_evidence()

    with pytest.raises(FrozenInstanceError):
        evidence.reason = "changed"


def test_resolver_protocol_requires_inspect():
    class ValidResolver:
        def inspect(self, record: ExecutionJournalRecord):
            return make_evidence(identity=record.identity)

    assert isinstance(ValidResolver(), ToolReconciliationResolver)
    assert not isinstance(object(), ToolReconciliationResolver)


def test_resolver_contract_accepts_journal_record(identity):
    class ValidResolver:
        def inspect(self, record):
            return make_evidence(identity=record.identity)

    record = ExecutionJournalRecord(
        identity=identity,
        state=ExecutionState.RECONCILING,
    )

    evidence = ValidResolver().inspect(record)

    assert evidence.identity == identity


def test_nested_result_is_recursively_immutable():
    original = {
        "metadata": {"tags": ["alpha", "beta"]},
        "written": True,
    }

    evidence = make_evidence(result=original)

    original["metadata"]["tags"].append("mutated")
    original["written"] = False

    assert evidence.result["written"] is True
    assert evidence.result["metadata"]["tags"] == ("alpha", "beta")

    with pytest.raises(TypeError):
        evidence.result["written"] = False

    with pytest.raises(TypeError):
        evidence.result["metadata"]["new"] = "value"


def test_nested_result_lists_are_immutable():
    evidence = make_evidence(
        result={"items": [{"value": 1}]}
    )

    with pytest.raises(AttributeError):
        evidence.result["items"].append({"value": 2})

    with pytest.raises(TypeError):
        evidence.result["items"][0]["value"] = 2


def test_thaw_result_returns_detached_json_compatible_data():
    evidence = make_evidence(
        result={"metadata": {"tags": ["alpha", "beta"]}}
    )

    result = evidence.thaw_result()

    assert result == {
        "metadata": {"tags": ["alpha", "beta"]}
    }

    result["metadata"]["tags"].append("changed")

    assert evidence.result["metadata"]["tags"] == ("alpha", "beta")


def test_explicit_none_result_remains_none_after_thaw():
    evidence = make_evidence(result=None)

    assert evidence.result_available is True
    assert evidence.thaw_result() is None

def test_nested_tuple_results_are_recursively_immutable():
    original = {
        "items": (
            {"status": "verified", "tags": ["safe"]},
        )
    }

    evidence = make_evidence(result=original)

    original["items"][0]["status"] = "tampered"
    original["items"][0]["tags"].append("mutated")

    assert evidence.result["items"][0]["status"] == "verified"
    assert evidence.result["items"][0]["tags"] == ("safe",)

    with pytest.raises(TypeError):
        evidence.result["items"][0]["status"] = "tampered"

    with pytest.raises(AttributeError):
        evidence.result["items"][0]["tags"].append("mutated")

    assert evidence.thaw_result() == {
        "items": [
            {"status": "verified", "tags": ["safe"]}
        ]
    }

