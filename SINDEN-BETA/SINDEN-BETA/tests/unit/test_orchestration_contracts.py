import pytest

from sinden.agent.orchestration.limits import OrchestrationLimits
from sinden.agent.orchestration.protocol import (
    OrchestrationStatus,
    ToolBatchResult,
    ToolOutcome,
    ToolOutcomeStatus,
)
from sinden.agent.orchestration.state import OrchestrationState
from sinden.agent.orchestration.trace import ExecutionTrace


def make_state():
    return OrchestrationState(
        trace=ExecutionTrace("trace-contract", session_id="session-contract"),
        messages=[{"role": "user", "content": "hello"}],
    )


def test_limits_defaults():
    limits = OrchestrationLimits()

    assert limits.max_model_iterations == 8
    assert limits.max_tool_calls == 32
    assert limits.max_tokens == 8192
    assert limits.max_replans == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_model_iterations": 0},
        {"max_tool_calls": -1},
        {"max_tokens": -1},
        {"max_replans": -1},
    ],
)
def test_limits_reject_invalid_values(kwargs):
    with pytest.raises(ValueError):
        OrchestrationLimits(**kwargs)


def test_limits_reject_boolean_values():
    with pytest.raises(TypeError):
        OrchestrationLimits(max_tool_calls=True)


def test_completed_tool_outcome():
    outcome = ToolOutcome(
        call_id="call-1",
        tool_name="workspace_read",
        status=ToolOutcomeStatus.COMPLETED,
        output={"content": "hello"},
    )

    assert outcome.to_dict()["status"] == "completed"


def test_tool_outcome_payload_is_immutable():
    source = {"nested": {"items": [1, 2]}}
    outcome = ToolOutcome(
        call_id="call-2",
        tool_name="workspace_read",
        status=ToolOutcomeStatus.COMPLETED,
        output=source,
    )

    source["nested"]["items"].append(3)

    assert outcome.output["nested"]["items"] == (1, 2)


def test_denial_requires_reason_code():
    with pytest.raises(ValueError, match="reason_code"):
        ToolOutcome(
            call_id="call-3",
            tool_name="workspace_write",
            status=ToolOutcomeStatus.DENIED,
        )


def test_unknown_outcome_requires_explanation():
    with pytest.raises(ValueError, match="error"):
        ToolOutcome(
            call_id="call-4",
            tool_name="workspace_write",
            status=ToolOutcomeStatus.OUTCOME_UNKNOWN,
        )


def test_state_preserves_successful_results_after_failure():
    state = make_state()

    state.add_tool_outcome(ToolOutcome(
        call_id="call-1",
        tool_name="workspace_read",
        status=ToolOutcomeStatus.COMPLETED,
        output={"content": "valid result"},
    ))
    state.add_tool_outcome(ToolOutcome(
        call_id="call-2",
        tool_name="workspace_write",
        status=ToolOutcomeStatus.FAILED,
        error="write failed",
    ))

    assert len(state.tool_outcomes) == 2
    assert state.has_successful_tools
    assert state.has_failures


def make_batch(state, outcomes, *, iteration=None, trace_id=None):
    return ToolBatchResult(
        trace_id=trace_id or state.trace.trace_id,
        iteration=state.iteration if iteration is None else iteration,
        outcomes=tuple(outcomes),
        stopped_reason=(
            "batch_stopped"
            if any(x.status is ToolOutcomeStatus.SKIPPED for x in outcomes)
            else None
        ),
    )


def test_add_tool_batch_ingests_all_outcomes_atomically():
    state = make_state()
    state.begin_iteration(2)

    batch = make_batch(state, (
        ToolOutcome(
            call_id="batch-1",
            tool_name="workspace_read",
            status=ToolOutcomeStatus.COMPLETED,
            output={"content": "preserved"},
            call_index=0,
        ),
        ToolOutcome(
            call_id="batch-2",
            tool_name="workspace_write",
            status=ToolOutcomeStatus.FAILED,
            error="write failed",
            call_index=1,
        ),
    ))

    state.add_tool_batch(batch)

    assert state.tool_outcomes == list(batch.outcomes)
    assert state.has_successful_tools
    assert state.has_failures
    assert state.status is OrchestrationStatus.RUNNING


def test_add_tool_batch_rejects_trace_mismatch_atomically():
    state = make_state()
    state.begin_iteration(1)

    batch = make_batch(
        state,
        (ToolOutcome(
            call_id="trace-mismatch",
            tool_name="workspace_read",
            status=ToolOutcomeStatus.COMPLETED,
            call_index=0,
        ),),
        trace_id="another-trace",
    )

    with pytest.raises(ValueError, match="trace_id"):
        state.add_tool_batch(batch)

    assert state.tool_outcomes == []
    assert state.status is OrchestrationStatus.RUNNING


def test_add_tool_batch_rejects_iteration_mismatch_atomically():
    state = make_state()
    state.begin_iteration(2)

    batch = make_batch(
        state,
        (ToolOutcome(
            call_id="iteration-mismatch",
            tool_name="workspace_read",
            status=ToolOutcomeStatus.COMPLETED,
            call_index=0,
        ),),
        iteration=2,
    )

    with pytest.raises(ValueError, match="iteration"):
        state.add_tool_batch(batch)

    assert state.tool_outcomes == []


def test_add_tool_batch_rejects_existing_call_id_atomically():
    state = make_state()
    state.begin_iteration(2)

    state.add_tool_outcome(ToolOutcome(
        call_id="existing-call",
        tool_name="workspace_read",
        status=ToolOutcomeStatus.COMPLETED,
    ))

    batch = make_batch(state, (
        ToolOutcome(
            call_id="new-call",
            tool_name="workspace_read",
            status=ToolOutcomeStatus.COMPLETED,
            call_index=0,
        ),
        ToolOutcome(
            call_id="existing-call",
            tool_name="workspace_write",
            status=ToolOutcomeStatus.COMPLETED,
            call_index=1,
        ),
    ))

    with pytest.raises(ValueError, match="already recorded"):
        state.add_tool_batch(batch)

    assert [x.call_id for x in state.tool_outcomes] == ["existing-call"]


def test_add_tool_batch_cannot_be_ingested_twice():
    state = make_state()
    state.begin_iteration(1)

    batch = make_batch(state, (
        ToolOutcome(
            call_id="single-batch-call",
            tool_name="workspace_read",
            status=ToolOutcomeStatus.COMPLETED,
            call_index=0,
        ),
    ))

    state.add_tool_batch(batch)

    with pytest.raises(ValueError, match="already ingested"):
        state.add_tool_batch(batch)

    assert len(state.tool_outcomes) == 1


def test_add_tool_batch_preserves_results_before_unknown_transition():
    state = make_state()
    state.begin_iteration(1)

    batch = make_batch(state, (
        ToolOutcome(
            call_id="completed-call",
            tool_name="workspace_read",
            status=ToolOutcomeStatus.COMPLETED,
            call_index=0,
        ),
        ToolOutcome(
            call_id="unknown-call",
            tool_name="workspace_write",
            status=ToolOutcomeStatus.OUTCOME_UNKNOWN,
            error="side effect may have occurred",
            reason_code="pipeline_exception",
            call_index=1,
        ),
        ToolOutcome(
            call_id="skipped-call",
            tool_name="workspace_delete",
            status=ToolOutcomeStatus.SKIPPED,
            reason_code="prior_call_stopped_batch",
            call_index=2,
        ),
    ))

    state.add_tool_batch(batch)

    assert len(state.tool_outcomes) == 3
    assert state.has_successful_tools
    assert state.status is OrchestrationStatus.OUTCOME_UNKNOWN


def test_add_tool_batch_escalation_enters_waiting_approval():
    state = make_state()
    state.begin_iteration(1)

    batch = make_batch(state, (
        ToolOutcome(
            call_id="approval-call",
            tool_name="workspace_write",
            status=ToolOutcomeStatus.ESCALATED,
            call_index=0,
        ),
    ))

    state.add_tool_batch(batch)

    assert state.status is OrchestrationStatus.WAITING_APPROVAL
    assert len(state.tool_outcomes) == 1


def test_escalation_moves_state_to_waiting_approval():
    state = make_state()

    state.add_tool_outcome(ToolOutcome(
        call_id="call-5",
        tool_name="workspace_write",
        status=ToolOutcomeStatus.ESCALATED,
    ))

    assert state.status is OrchestrationStatus.WAITING_APPROVAL


def test_unknown_side_effect_moves_state_to_unknown():
    state = make_state()

    state.add_tool_outcome(ToolOutcome(
        call_id="call-6",
        tool_name="workspace_write",
        status=ToolOutcomeStatus.OUTCOME_UNKNOWN,
        error="deadline exceeded after execution began",
    ))

    assert state.status is OrchestrationStatus.OUTCOME_UNKNOWN


def test_duplicate_tool_outcome_is_rejected():
    state = make_state()
    outcome = ToolOutcome(
        call_id="call-7",
        tool_name="workspace_read",
        status=ToolOutcomeStatus.COMPLETED,
    )

    state.add_tool_outcome(outcome)

    with pytest.raises(ValueError, match="Duplicate"):
        state.add_tool_outcome(outcome)


def test_checkpoint_does_not_contain_grant_token():
    state = make_state()
    state.pending_approval_id = "approval-ref-1"

    checkpoint = state.to_checkpoint()

    assert checkpoint["pending_approval_id"] == "approval-ref-1"
    assert "grant_token" not in checkpoint
    assert "approval_token" not in checkpoint


def test_token_usage_is_cumulative():
    state = make_state()

    state.add_token_usage(100)
    state.add_token_usage(50)

    assert state.token_usage == 150


def test_iteration_counter_respects_limit():
    state = make_state()

    assert state.begin_iteration(2) == 1
    assert state.begin_iteration(2) == 2

    with pytest.raises(RuntimeError, match="iteration limit"):
        state.begin_iteration(2)


def test_tool_call_counter_respects_limit():
    state = make_state()

    assert state.record_tool_call(1) == 1

    with pytest.raises(RuntimeError, match="Tool call limit"):
        state.record_tool_call(1)


def test_replan_counter_respects_limit():
    state = make_state()

    assert state.record_replan(2) == 1
    assert state.record_replan(2) == 2

    with pytest.raises(RuntimeError, match="Re-plan limit"):
        state.record_replan(2)


def test_running_can_transition_to_partial():
    state = make_state()

    state.transition_to(OrchestrationStatus.PARTIAL)

    assert state.status is OrchestrationStatus.PARTIAL
    assert state.is_terminal


def test_terminal_state_cannot_resume():
    state = make_state()
    state.transition_to(OrchestrationStatus.FAILED)

    with pytest.raises(RuntimeError, match="Invalid orchestration transition"):
        state.transition_to(OrchestrationStatus.RUNNING)


def test_waiting_approval_can_resume_to_running():
    state = make_state()
    state.transition_to(OrchestrationStatus.WAITING_APPROVAL)

    assert not state.is_terminal

    state.transition_to(OrchestrationStatus.RUNNING)

    assert state.status is OrchestrationStatus.RUNNING


def test_waiting_approval_can_be_cancelled():
    state = make_state()
    state.transition_to(OrchestrationStatus.WAITING_APPROVAL)
    state.transition_to(OrchestrationStatus.CANCELLED)

    assert state.is_terminal


def test_counters_cannot_advance_after_terminal_transition():
    state = make_state()
    state.transition_to(OrchestrationStatus.SUCCEEDED)

    with pytest.raises(RuntimeError):
        state.begin_iteration(10)

    with pytest.raises(RuntimeError):
        state.record_tool_call(10)

    with pytest.raises(RuntimeError):
        state.record_replan(10)
