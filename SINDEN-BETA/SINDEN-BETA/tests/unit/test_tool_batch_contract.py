import pytest

from sinden.agent.orchestration import (
    ToolBatchResult,
    ToolBatchStatus,
    ToolOutcome,
    ToolOutcomeStatus,
)


def outcome(index, status, **kwargs):
    return ToolOutcome(
        call_id=f"call-{index}",
        tool_name=f"tool-{index}",
        status=status,
        call_index=index,
        **kwargs,
    )


def test_legacy_tool_outcome_constructor_remains_compatible():
    item = ToolOutcome(
        call_id="legacy-call",
        tool_name="workspace_read",
        status=ToolOutcomeStatus.COMPLETED,
    )

    assert item.call_index is None


def test_call_index_is_serialized():
    item = outcome(0, ToolOutcomeStatus.COMPLETED)

    assert item.to_dict()["call_index"] == 0


@pytest.mark.parametrize("value", [-1, True, 1.5, "0"])
def test_call_index_rejects_invalid_values(value):
    with pytest.raises((TypeError, ValueError)):
        ToolOutcome(
            call_id="call-invalid",
            tool_name="workspace_read",
            status=ToolOutcomeStatus.COMPLETED,
            call_index=value,
        )


def test_skipped_outcome_requires_reason_code():
    with pytest.raises(ValueError, match="reason_code"):
        outcome(0, ToolOutcomeStatus.SKIPPED)


def test_skipped_outcome_requires_batch_stop_reason():
    skipped = outcome(
        0,
        ToolOutcomeStatus.SKIPPED,
        reason_code="prior_call_failed",
    )

    with pytest.raises(ValueError, match="stopped_reason"):
        ToolBatchResult(
            trace_id="trace-1",
            iteration=1,
            outcomes=(skipped,),
        )


def test_batch_preserves_original_order_and_partial_success():
    completed = outcome(0, ToolOutcomeStatus.COMPLETED, output={"ok": True})
    denied = outcome(
        1,
        ToolOutcomeStatus.DENIED,
        reason_code="policy_denied",
    )
    skipped = outcome(
        2,
        ToolOutcomeStatus.SKIPPED,
        reason_code="fail_stop",
    )

    batch = ToolBatchResult(
        trace_id="trace-1",
        iteration=1,
        outcomes=(completed, denied, skipped),
        stopped_reason="tool_denied",
    )

    assert batch.status is ToolBatchStatus.PARTIAL
    assert [item.call_index for item in batch.outcomes] == [0, 1, 2]
    assert batch.to_dict()["outcomes"][2]["status"] == "skipped"


def test_batch_rejects_non_contiguous_call_indices():
    with pytest.raises(ValueError, match="contiguous"):
        ToolBatchResult(
            trace_id="trace-2",
            iteration=1,
            outcomes=(
                outcome(0, ToolOutcomeStatus.COMPLETED),
                outcome(2, ToolOutcomeStatus.COMPLETED),
            ),
        )


def test_batch_rejects_duplicate_call_ids():
    first = outcome(0, ToolOutcomeStatus.COMPLETED)
    second = ToolOutcome(
        call_id=first.call_id,
        tool_name="another_tool",
        status=ToolOutcomeStatus.COMPLETED,
        call_index=1,
    )

    with pytest.raises(ValueError, match="duplicate"):
        ToolBatchResult(
            trace_id="trace-3",
            iteration=1,
            outcomes=(first, second),
        )


def test_batch_status_succeeded_only_when_all_calls_complete():
    batch = ToolBatchResult(
        trace_id="trace-4",
        iteration=1,
        outcomes=(
            outcome(0, ToolOutcomeStatus.COMPLETED),
            outcome(1, ToolOutcomeStatus.COMPLETED),
        ),
    )

    assert batch.status is ToolBatchStatus.SUCCEEDED


def test_batch_status_failed_when_no_call_succeeds():
    batch = ToolBatchResult(
        trace_id="trace-5",
        iteration=1,
        outcomes=(
            outcome(
                0,
                ToolOutcomeStatus.DENIED,
                reason_code="policy_denied",
            ),
        ),
    )

    assert batch.status is ToolBatchStatus.FAILED


@pytest.mark.parametrize(
    ("failure_status", "expected_status"),
    [
        (ToolOutcomeStatus.DENIED, ToolBatchStatus.FAILED),
        (ToolOutcomeStatus.FAILED, ToolBatchStatus.FAILED),
    ],
)
def test_batch_failure_with_skipped_calls_remains_failed(
    failure_status,
    expected_status,
):
    failure_kwargs = (
        {"reason_code": "policy_denied"}
        if failure_status is ToolOutcomeStatus.DENIED
        else {}
    )

    batch = ToolBatchResult(
        trace_id="trace-failure-skipped",
        iteration=1,
        outcomes=(
            outcome(0, failure_status, **failure_kwargs),
            outcome(
                1,
                ToolOutcomeStatus.SKIPPED,
                reason_code="prior_call_stopped_batch",
            ),
        ),
        stopped_reason="policy_denied",
    )

    assert batch.status is expected_status


def test_batch_all_skipped_is_stopped():
    batch = ToolBatchResult(
        trace_id="trace-all-skipped",
        iteration=1,
        outcomes=(
            outcome(
                0,
                ToolOutcomeStatus.SKIPPED,
                reason_code="deadline_exceeded",
            ),
            outcome(
                1,
                ToolOutcomeStatus.SKIPPED,
                reason_code="deadline_exceeded",
            ),
        ),
        stopped_reason="deadline_exceeded",
    )

    assert batch.status is ToolBatchStatus.STOPPED


def test_batch_status_unknown_takes_precedence():
    batch = ToolBatchResult(
        trace_id="trace-6",
        iteration=1,
        outcomes=(
            outcome(
                0,
                ToolOutcomeStatus.OUTCOME_UNKNOWN,
                error="side effect may have occurred",
            ),
            outcome(
                1,
                ToolOutcomeStatus.SKIPPED,
                reason_code="fail_stop",
            ),
        ),
        stopped_reason="outcome_unknown",
    )

    assert batch.status is ToolBatchStatus.OUTCOME_UNKNOWN


def test_batch_rejects_invalid_iteration():
    with pytest.raises(ValueError, match="iteration"):
        ToolBatchResult(
            trace_id="trace-7",
            iteration=-1,
            outcomes=(outcome(0, ToolOutcomeStatus.COMPLETED),),
        )
