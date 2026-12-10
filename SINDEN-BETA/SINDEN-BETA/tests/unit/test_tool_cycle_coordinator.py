from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from sinden.agent.orchestration.coordinator import ToolCycleCoordinator
from sinden.agent.orchestration import (
    ExecutionTrace,
    OrchestrationLimits,
    OrchestrationStatus,
    SequentialToolExecutor,
    ToolOutcome,
    ToolOutcomeStatus,
)
from sinden.llm import ModelResponse, ToolCall, ToolDefinition
from sinden.runtime import ExecutionContext, Deadline
from sinden.security import (
    ApprovalManager,
    AuditLogger,
    ExecutionScope,
    OwnerAuthority,
    SecurityGate,
    SecurityPolicy,
)
from sinden.tools import ToolDispatcher, ToolExecutor, ToolRegistry, ToolSpec


SCHEMA = {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "required": ["path"],
    "additionalProperties": False,
}


def make_response(text="response", calls=(), input_tokens=2, output_tokens=2):
    return ModelResponse(
        text=text,
        model_id="test-model",
        provider="test-provider",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        tool_calls=tuple(calls),
    )


def make_call(call_id="call-1"):
    return ToolCall(
        id=call_id,
        name="workspace_read",
        arguments={"path": "notes.txt"},
    )


class QueueRouter:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def generate(self, request, **kwargs):
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("Unexpected extra model request.")
        return self.responses.pop(0)


class ControlledPipeline:
    def __init__(self, status, *, reason_code=None, error=None):
        self.status = status
        self.reason_code = reason_code
        self.error = error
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
        return ToolOutcome(
            call_id=call.id,
            tool_name=call.name,
            status=self.status,
            reason_code=self.reason_code,
            error=self.error,
        )


def make_harness(
    responses,
    *,
    pipeline=None,
    limits=None,
    executor_limits=None,
    handler=None,
):
    workspace = str(Path.cwd().resolve())
    policy = SecurityPolicy(
        allowed_tools=("workspace_read",),
        authorized_workspaces=(workspace,),
    )

    registry = ToolRegistry(policy)
    spec = ToolSpec(
        name="workspace_read",
        capability="read",
        description="Read authorized workspace data",
        handler=handler or (lambda payload: {"read": payload["path"]}),
        input_schema=SCHEMA,
    )
    registry.register(spec)

    if pipeline is None:
        audit = AuditLogger()
        authority = OwnerAuthority("owner", audit)
        authority.grant(
            "owner",
            "read",
            "project",
            datetime.now(timezone.utc) + timedelta(minutes=10),
        )
        gate = SecurityGate(
            policy,
            authority,
            ApprovalManager("owner"),
            audit,
        )
        dispatcher = ToolDispatcher(ToolExecutor(registry, gate, audit))

        from sinden.agent.orchestration import DispatcherSecurityPipeline
        pipeline = DispatcherSecurityPipeline(dispatcher)

    trace = ExecutionTrace("trace-coordinator")
    executor = SequentialToolExecutor(
        pipeline,
        trace,
        limits=executor_limits,
    )
    context = ExecutionContext(
        trace_id=trace.trace_id,
        requester_id="trusted-requester",
        scope=ExecutionScope("project", workspace=workspace),
        deadline=Deadline.after(30),
    )
    router = QueueRouter(responses)
    coordinator = ToolCycleCoordinator(
        router,
        registry,
        executor,
        limits=limits,
    )
    return coordinator, router, context, trace, registry


def test_final_response_without_tool_calls_succeeds():
    coordinator, router, context, trace, _ = make_harness(
        [make_response("finished")]
    )

    state = coordinator.run(
        [{"role": "user", "content": "hello"}],
        context=context,
    )

    assert state.status is OrchestrationStatus.SUCCEEDED
    assert state.final_response.text == "finished"
    assert len(router.requests) == 1
    assert state.iteration == 1
    assert state.token_usage == 4
    assert any(event.kind == "model_response_received" for event in trace.events)


def test_real_security_pipeline_executes_tool_then_requests_final_response():
    executed = []

    def handler(payload):
        executed.append(payload["path"])
        return {"read": payload["path"]}

    coordinator, router, context, _, _ = make_harness(
        [
            make_response(calls=[make_call()]),
            make_response("tool work completed"),
        ],
        handler=handler,
    )

    state = coordinator.run(
        [{"role": "user", "content": "read notes"}],
        context=context,
    )

    assert state.status is OrchestrationStatus.SUCCEEDED
    assert len(executed) == 1
    assert Path(executed[0]).name == "notes.txt"
    assert len(router.requests) == 2
    assert state.tool_call_count == 1
    assert state.tool_outcomes[0].status is ToolOutcomeStatus.COMPLETED

    second_request = router.requests[1]
    assert second_request.messages[-1]["role"] == "tool"
    assert second_request.messages[-1]["tool_call_id"] == "call-1"
    assert second_request.messages[-1]["content"]["status"] == "completed"


def test_model_receives_public_definitions_without_handlers_or_security_metadata():
    coordinator, router, context, _, _ = make_harness(
        [make_response("done")]
    )

    coordinator.run(
        [{"role": "user", "content": "hello"}],
        context=context,
    )

    offered = router.requests[0].tools
    assert len(offered) == 1
    assert isinstance(offered[0], ToolDefinition)
    assert offered[0].name == "workspace_read"
    assert not hasattr(offered[0], "handler")
    assert not hasattr(offered[0], "capability")
    assert not hasattr(offered[0], "requires_shell")


def test_denied_tool_stops_model_cycle_without_retry():
    pipeline = ControlledPipeline(
        ToolOutcomeStatus.DENIED,
        reason_code="permission_denied",
    )
    coordinator, router, context, _, _ = make_harness(
        [make_response(calls=[make_call()])],
        pipeline=pipeline,
    )

    state = coordinator.run(
        [{"role": "user", "content": "read notes"}],
        context=context,
    )

    assert state.status is OrchestrationStatus.FAILED
    assert len(router.requests) == 1
    assert pipeline.calls == ["call-1"]
    assert state.tool_outcomes[0].status is ToolOutcomeStatus.DENIED


def test_unknown_side_effect_stops_without_retry():
    pipeline = ControlledPipeline(
        ToolOutcomeStatus.OUTCOME_UNKNOWN,
        reason_code="pipeline_exception",
        error="execution result is uncertain",
    )
    coordinator, router, context, _, _ = make_harness(
        [make_response(calls=[make_call()])],
        pipeline=pipeline,
    )

    state = coordinator.run(
        [{"role": "user", "content": "read notes"}],
        context=context,
    )

    assert state.status is OrchestrationStatus.OUTCOME_UNKNOWN
    assert len(router.requests) == 1
    assert pipeline.calls == ["call-1"]


def test_escalated_tool_enters_waiting_approval_and_stops():
    pipeline = ControlledPipeline(ToolOutcomeStatus.ESCALATED)
    coordinator, router, context, _, _ = make_harness(
        [make_response(calls=[make_call()])],
        pipeline=pipeline,
    )

    state = coordinator.run(
        [{"role": "user", "content": "perform protected action"}],
        context=context,
    )

    assert state.status is OrchestrationStatus.WAITING_APPROVAL
    assert len(router.requests) == 1
    assert pipeline.calls == ["call-1"]


def test_cumulative_tool_limit_blocks_later_model_tool_call():
    pipeline = ControlledPipeline(ToolOutcomeStatus.COMPLETED)
    coordinator, router, context, _, _ = make_harness(
        [
            make_response(calls=[make_call("call-1")]),
            make_response(calls=[make_call("call-2")]),
        ],
        pipeline=pipeline,
        limits=OrchestrationLimits(
            max_model_iterations=5,
            max_tool_calls=1,
            max_tokens=100,
        ),
    )

    state = coordinator.run(
        [{"role": "user", "content": "read twice"}],
        context=context,
    )

    assert state.status is OrchestrationStatus.FAILED
    assert state.tool_call_count == 1
    assert pipeline.calls == ["call-1"]
    assert len(router.requests) == 2
    assert state.tool_outcomes[-1].status is ToolOutcomeStatus.SKIPPED


def test_executor_batch_limit_marks_overflow_as_skipped():
    pipeline = ControlledPipeline(ToolOutcomeStatus.COMPLETED)
    coordinator, router, context, _, _ = make_harness(
        [
            make_response(
                calls=[make_call("call-1"), make_call("call-2")]
            )
        ],
        pipeline=pipeline,
        executor_limits=OrchestrationLimits(max_tool_calls=1),
    )

    state = coordinator.run(
        [{"role": "user", "content": "read both"}],
        context=context,
    )

    assert state.status is OrchestrationStatus.PARTIAL
    assert pipeline.calls == ["call-1"]
    assert state.tool_call_count == 1
    assert [item.status for item in state.tool_outcomes] == [
        ToolOutcomeStatus.COMPLETED,
        ToolOutcomeStatus.SKIPPED,
    ]


def test_token_limit_stops_after_over_budget_response():
    coordinator, router, context, _, _ = make_harness(
        [make_response("too many tokens", input_tokens=4, output_tokens=3)],
        limits=OrchestrationLimits(max_tokens=5),
    )

    state = coordinator.run(
        [{"role": "user", "content": "hello"}],
        context=context,
    )

    assert state.status is OrchestrationStatus.FAILED
    assert state.token_usage == 7
    assert state.final_response.text == "too many tokens"
    assert len(router.requests) == 1


def test_context_trace_mismatch_is_rejected():
    coordinator, _, context, _, _ = make_harness([make_response("done")])
    wrong_context = ExecutionContext(
        trace_id="another-trace",
        requester_id=context.requester_id,
        scope=context.scope,
        deadline=Deadline.after(30),
    )

    with pytest.raises(ValueError, match="trace IDs must match"):
        coordinator.run(
            [{"role": "user", "content": "hello"}],
            context=wrong_context,
        )


def test_reused_call_id_across_iterations_is_rejected_before_execution():
    from pathlib import Path

    executed = []

    def handler(payload):
        executed.append(payload["path"])
        return {"read": payload["path"]}

    coordinator, _, context, _, _ = make_harness(
        [
            make_response(calls=[make_call("reused-id")]),
            make_response(calls=[make_call("reused-id")]),
        ],
        handler=handler,
    )

    state = coordinator.run(
        [{"role": "user", "content": "read twice"}],
        context=context,
    )

    assert state.status is OrchestrationStatus.FAILED
    assert len(executed) == 1
    assert Path(executed[0]).name == "notes.txt"
    assert state.tool_call_count == 1
    assert len(state.tool_outcomes) == 1
