import pytest

from sinden.agent.orchestration import (
    ExecutionTrace,
    OrchestrationLimits,
    SequentialToolExecutor,
    ToolBatchStatus,
    ToolOutcome,
    ToolOutcomeStatus,
)
from sinden.llm.interface import ToolCall, ToolDefinition
from sinden.runtime.context import ExecutionContext
from sinden.runtime.deadline import Deadline
from sinden.security.scope import ExecutionScope


class FakePipeline:
    def __init__(self, results=None, raise_at=None):
        self.results = results or {}
        self.raise_at = raise_at
        self.calls = []

    def execute_once(
        self,
        call,
        *,
        offered_tools,
        context,
        iteration,
        call_index,
        approval_id=None,
    ):
        self.calls.append(call.id)

        if self.raise_at == call.id:
            raise RuntimeError("simulated uncertain execution")

        return self.results.get(
            call.id,
            ToolOutcome(
                call_id=call.id,
                tool_name=call.name,
                status=ToolOutcomeStatus.COMPLETED,
                output={"ok": True},
            ),
        )


@pytest.fixture
def setup():
    trace = ExecutionTrace("trace-sequential")
    context = ExecutionContext(
        trace_id="trace-sequential",
        requester_id="trusted-requester",
        scope=ExecutionScope(name="project"),
        deadline=Deadline.after(30),
    )
    calls = tuple(
        ToolCall(id=f"call-{i}", name="workspace_read", arguments={})
        for i in range(3)
    )
    offered = (
        ToolDefinition(
            name="workspace_read",
            description="Read workspace files",
            input_schema={"type": "object"},
        ),
    )
    return trace, context, calls, offered


def test_executes_calls_sequentially_in_original_order(setup):
    trace, context, calls, offered = setup
    pipeline = FakePipeline()
    executor = SequentialToolExecutor(pipeline, trace)

    result = executor.execute(
        calls,
        offered_tools=offered,
        context=context,
        iteration=1,
    )

    assert pipeline.calls == ["call-0", "call-1", "call-2"]
    assert [item.call_index for item in result.outcomes] == [0, 1, 2]
    assert result.status is ToolBatchStatus.SUCCEEDED


def test_denial_stops_later_calls_and_marks_them_skipped(setup):
    trace, context, calls, offered = setup
    denied = ToolOutcome(
        call_id="call-1",
        tool_name="workspace_read",
        status=ToolOutcomeStatus.DENIED,
        reason_code="policy_denied",
    )
    pipeline = FakePipeline({"call-1": denied})
    executor = SequentialToolExecutor(pipeline, trace)

    result = executor.execute(
        calls,
        offered_tools=offered,
        context=context,
        iteration=1,
    )

    assert pipeline.calls == ["call-0", "call-1"]
    assert [item.status for item in result.outcomes] == [
        ToolOutcomeStatus.COMPLETED,
        ToolOutcomeStatus.DENIED,
        ToolOutcomeStatus.SKIPPED,
    ]
    assert [item.call_index for item in result.outcomes] == [0, 1, 2]
    assert result.status is ToolBatchStatus.PARTIAL


def test_escalation_stops_later_calls(setup):
    trace, context, calls, offered = setup
    escalated = ToolOutcome(
        call_id="call-0",
        tool_name="workspace_read",
        status=ToolOutcomeStatus.ESCALATED,
    )
    pipeline = FakePipeline({"call-0": escalated})
    executor = SequentialToolExecutor(pipeline, trace)

    result = executor.execute(
        calls,
        offered_tools=offered,
        context=context,
        iteration=1,
    )

    assert pipeline.calls == ["call-0"]
    assert result.status is ToolBatchStatus.WAITING_APPROVAL
    assert [item.status for item in result.outcomes] == [
        ToolOutcomeStatus.ESCALATED,
        ToolOutcomeStatus.SKIPPED,
        ToolOutcomeStatus.SKIPPED,
    ]


def test_pipeline_exception_becomes_outcome_unknown(setup):
    trace, context, calls, offered = setup
    pipeline = FakePipeline(raise_at="call-1")
    executor = SequentialToolExecutor(pipeline, trace)

    result = executor.execute(
        calls,
        offered_tools=offered,
        context=context,
        iteration=1,
    )

    assert pipeline.calls == ["call-0", "call-1"]
    assert result.outcomes[1].status is ToolOutcomeStatus.OUTCOME_UNKNOWN
    assert result.outcomes[2].status is ToolOutcomeStatus.SKIPPED
    assert result.status is ToolBatchStatus.OUTCOME_UNKNOWN


def test_pipeline_identity_mismatch_becomes_outcome_unknown(setup):
    trace, context, calls, offered = setup
    mismatched = ToolOutcome(
        call_id="spoofed-id",
        tool_name="workspace_read",
        status=ToolOutcomeStatus.COMPLETED,
    )
    pipeline = FakePipeline({"call-0": mismatched})
    executor = SequentialToolExecutor(pipeline, trace)

    result = executor.execute(
        calls,
        offered_tools=offered,
        context=context,
        iteration=1,
    )

    assert result.outcomes[0].status is ToolOutcomeStatus.OUTCOME_UNKNOWN
    assert result.outcomes[1].status is ToolOutcomeStatus.SKIPPED


def test_deadline_expiry_skips_calls_without_execution(setup):
    trace, context, calls, offered = setup
    expired_context = ExecutionContext(
        trace_id=context.trace_id,
        requester_id=context.requester_id,
        scope=context.scope,
        deadline=Deadline(expires_at=Deadline.after(1).expires_at - 2),
    )
    pipeline = FakePipeline()
    executor = SequentialToolExecutor(pipeline, trace)

    result = executor.execute(
        calls,
        offered_tools=offered,
        context=expired_context,
        iteration=1,
    )

    assert pipeline.calls == []
    assert all(
        item.status is ToolOutcomeStatus.SKIPPED
        for item in result.outcomes
    )
    assert result.status is ToolBatchStatus.STOPPED


def test_trace_records_start_completion_and_skips(setup):
    trace, context, calls, offered = setup
    denied = ToolOutcome(
        call_id="call-0",
        tool_name="workspace_read",
        status=ToolOutcomeStatus.DENIED,
        reason_code="policy_denied",
    )
    executor = SequentialToolExecutor(
        FakePipeline({"call-0": denied}),
        trace,
    )

    executor.execute(
        calls,
        offered_tools=offered,
        context=context,
        iteration=1,
    )

    kinds = [event.kind for event in trace.events]
    assert "tool_call_started" in kinds
    assert "tool_call_completed" in kinds
    assert kinds.count("tool_call_skipped") == 2
    assert kinds[-1] == "tool_batch_completed"


def test_batch_limit_is_enforced(setup):
    trace, context, calls, offered = setup
    executor = SequentialToolExecutor(
        FakePipeline(),
        trace,
        OrchestrationLimits(max_tool_calls=2),
    )

    with pytest.raises(RuntimeError, match="batch limit"):
        executor.execute(
            calls,
            offered_tools=offered,
            context=context,
            iteration=1,
        )


def test_context_trace_mismatch_is_rejected(setup):
    trace, context, calls, offered = setup
    wrong_context = ExecutionContext(
        trace_id="another-trace",
        requester_id=context.requester_id,
        scope=context.scope,
        deadline=Deadline.after(30),
    )
    executor = SequentialToolExecutor(FakePipeline(), trace)

    with pytest.raises(ValueError, match="trace IDs"):
        executor.execute(
            calls,
            offered_tools=offered,
            context=wrong_context,
            iteration=1,
        )


def test_empty_batch_is_rejected(setup):
    trace, context, _, offered = setup
    executor = SequentialToolExecutor(FakePipeline(), trace)

    with pytest.raises(ValueError, match="cannot be empty"):
        executor.execute(
            (),
            offered_tools=offered,
            context=context,
            iteration=1,
        )
