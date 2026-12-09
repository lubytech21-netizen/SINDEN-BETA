import pytest

from sinden.agent import SindenAgent
from sinden.agent.orchestration.protocol import (
    OrchestrationStatus,
    ToolOutcome,
    ToolOutcomeStatus,
)
from sinden.agent.orchestration.trace import ExecutionTrace
from sinden.agent.result import AgentResult
from sinden.kernel.state import TaskState, TaskStatus
from sinden.llm.interface import ModelResponse


def make_result(
    *,
    orchestration_status=None,
    execution_trace=None,
    tool_outcomes=(),
    iterations=0,
):
    agent = SindenAgent()
    plan = agent.planner.plan("Test result compatibility")
    task = TaskState(goal="Test result compatibility")
    task.transition(TaskStatus.READY)
    task.transition(TaskStatus.RUNNING)
    task.transition(TaskStatus.SUCCEEDED)

    response = ModelResponse(
        text="Test response",
        model_id="test-model",
        provider="test-provider",
    )

    return AgentResult(
        session_id="result-session",
        task=task,
        plan=plan,
        response=response,
        token_usage=10,
        orchestration_status=orchestration_status,
        execution_trace=execution_trace,
        tool_outcomes=tool_outcomes,
        iterations=iterations,
    )


def test_original_agent_result_constructor_remains_compatible():
    result = make_result()

    assert result.session_id == "result-session"
    assert result.succeeded
    assert result.orchestration_succeeded
    assert result.response.text == "Test response"
    assert result.token_usage == 10


def test_legacy_success_is_derived_from_kernel_status():
    result = make_result()

    assert result.succeeded is True
    assert (
        result.effective_orchestration_status
        is OrchestrationStatus.SUCCEEDED
    )


@pytest.mark.parametrize(
    "status",
    [
        OrchestrationStatus.PARTIAL,
        OrchestrationStatus.WAITING_APPROVAL,
        OrchestrationStatus.OUTCOME_UNKNOWN,
        OrchestrationStatus.FAILED,
    ],
)
def test_non_success_orchestration_is_never_reported_as_succeeded(status):
    result = make_result(orchestration_status=status)

    # Legacy property remains tied to the kernel task.
    assert result.succeeded is True

    # New property reports the actual orchestration status.
    assert result.orchestration_succeeded is False


def test_partial_result_keeps_successful_tool_outcome():
    outcome = ToolOutcome(
        call_id="call-1",
        tool_name="workspace_read",
        status=ToolOutcomeStatus.COMPLETED,
        output={"content": "preserved"},
    )

    result = make_result(
        orchestration_status=OrchestrationStatus.PARTIAL,
        tool_outcomes=(outcome,),
        iterations=2,
    )

    data = result.to_dict()

    assert data["orchestration"]["status"] == "partial"
    assert data["orchestration"]["iterations"] == 2
    assert data["orchestration"]["tool_outcomes"][0]["output"] == {
        "content": "preserved"
    }


def test_execution_trace_is_serialized_when_present():
    trace = ExecutionTrace("trace-result", session_id="result-session")
    trace.append("model_started", iteration=1)

    result = make_result(execution_trace=trace)
    data = result.to_dict()

    assert data["orchestration"]["execution_trace"]["trace_id"] == (
        "trace-result"
    )
    assert data["orchestration"]["execution_trace"]["event_count"] == 1


def test_missing_trace_is_serialized_as_none():
    result = make_result()

    assert result.to_dict()["orchestration"]["execution_trace"] is None


def test_tool_outcomes_are_stored_as_tuple():
    outcome = ToolOutcome(
        call_id="call-2",
        tool_name="workspace_read",
        status=ToolOutcomeStatus.COMPLETED,
    )

    result = make_result(tool_outcomes=[outcome])

    assert isinstance(result.tool_outcomes, tuple)
    assert result.tool_outcomes == (outcome,)


def test_duplicate_tool_call_ids_are_rejected():
    outcome = ToolOutcome(
        call_id="duplicate",
        tool_name="workspace_read",
        status=ToolOutcomeStatus.COMPLETED,
    )

    with pytest.raises(ValueError, match="duplicate call IDs"):
        make_result(tool_outcomes=(outcome, outcome))


def test_invalid_iteration_count_is_rejected():
    with pytest.raises(ValueError, match="iterations"):
        make_result(iterations=-1)


def test_original_agent_integration_behavior_is_preserved():
    agent = SindenAgent()

    result = agent.run("Compatibility test")

    assert result.response is None
    assert result.task.status is TaskStatus.FAILED
    assert result.succeeded is False
    assert result.orchestration_succeeded is False
