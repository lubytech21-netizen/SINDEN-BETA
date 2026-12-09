from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from sinden.agent import SindenAgent
from sinden.agent.registry import InternalAgentRegistry
from sinden.agent.orchestration import (
    OrchestrationStatus,
    ToolOutcomeStatus,
)
from sinden.agent.orchestration.factory import (
    OrchestrationRuntimeFactory,
    TrustedRunIdentity,
)
from sinden.kernel.state import TaskStatus
from sinden.llm import ModelResponse, ToolCall
from sinden.runtime import Deadline, ExecutionContext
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


class QueueRouter:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def generate(self, request, **kwargs):
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("Unexpected extra model request.")
        return self.responses.pop(0)


def make_response(text="response", calls=()):
    return ModelResponse(
        text=text,
        model_id="integration-model",
        provider="test-provider",
        input_tokens=2,
        output_tokens=2,
        tool_calls=tuple(calls),
    )


def make_call():
    return ToolCall(
        id="integration-call-1",
        name="workspace_read",
        arguments={"path": "notes.txt"},
    )



def make_trusted_identity(workspace):
    return TrustedRunIdentity(
        requester_id="trusted-requester",
        agent_id="sinden.integration.agent",
        scope=ExecutionScope("project", workspace=workspace),
    )


def make_runtime(handler, *, external=False):
    workspace = str(Path.cwd().resolve())
    policy = SecurityPolicy(
        allowed_tools=("workspace_read",),
        authorized_workspaces=(workspace,),
    )

    registry = ToolRegistry(policy)
    registry.register(
        ToolSpec(
            name="workspace_read",
            capability="read",
            description="Read an authorized workspace resource",
            handler=handler,
            input_schema=SCHEMA,
            external=external,
        )
    )

    audit = AuditLogger()
    authority = OwnerAuthority("owner", audit)
    authority.grant(
        "owner",
        "read",
        "project",
        datetime.now(timezone.utc) + timedelta(minutes=10),
    )
    approvals = ApprovalManager("owner")

    agent_registry = InternalAgentRegistry()
    agent_registry.register("sinden.integration.agent")

    gate = SecurityGate(
        policy,
        authority,
        approvals,
        audit,
        agent_registry=agent_registry,
        require_internal_agent=True,
    )
    dispatcher = ToolDispatcher(ToolExecutor(registry, gate, audit))

    def context_provider(trace_id, session_id, identity):
        return ExecutionContext(
            trace_id=trace_id,
            requester_id=identity.requester_id,
            agent_id=identity.agent_id,
            scope=identity.scope,
            deadline=Deadline.after(30),
            session_id=session_id,
        )

    factory = OrchestrationRuntimeFactory(
        dispatcher=dispatcher,
        registry=registry,
        context_provider=context_provider,
    )
    return factory, approvals, workspace


def test_agent_executes_tool_and_returns_final_model_response():
    executed = []

    def handler(payload):
        executed.append(payload["path"])
        return {"read": payload["path"]}

    factory, _, workspace = make_runtime(handler)
    router = QueueRouter([
        make_response(calls=[make_call()]),
        make_response("The file was read successfully."),
    ])
    agent = SindenAgent(
        router=router,
        orchestration_factory=factory,
    )

    result = agent.run(
        "Read notes.txt",
        session_id="orchestration-success",
        trusted_identity=make_trusted_identity(workspace),
    )

    assert result.task.status is TaskStatus.SUCCEEDED
    assert result.orchestration_status is OrchestrationStatus.SUCCEEDED
    assert result.response is not None
    assert result.response.text == "The file was read successfully."

    assert len(executed) == 1
    assert Path(executed[0]).name == "notes.txt"
    assert len(router.requests) == 2

    assert result.tool_outcomes[0].status is ToolOutcomeStatus.COMPLETED
    assert result.execution_trace is not None
    assert result.iterations == 2

    second_request = router.requests[1]
    assert second_request.messages[-1]["role"] == "tool"
    assert second_request.messages[-1]["tool_call_id"] == (
        "integration-call-1"
    )
    assert second_request.messages[-1]["content"]["status"] == "completed"

    messages = agent.working_memory.get(
        "orchestration-success",
        "messages",
    )
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
    ]


@pytest.mark.parametrize("approval_id", [None, "forged-approval-id"])
def test_external_tool_without_valid_approval_is_denied(approval_id):
    executed = []

    def handler(payload):
        executed.append(payload)
        return {"read": payload["path"]}

    factory, _, workspace = make_runtime(handler, external=True)
    router = QueueRouter([
        make_response(calls=[make_call()]),
    ])
    agent = SindenAgent(
        router=router,
        orchestration_factory=factory,
    )

    result = agent.run(
        "Read external notes.txt",
        session_id=f"external-denied-{approval_id}",
        approval_id=approval_id,
        trusted_identity=make_trusted_identity(workspace),
    )

    assert result.task.status is TaskStatus.FAILED
    assert result.orchestration_status is OrchestrationStatus.FAILED
    assert result.response is None

    assert executed == []
    assert len(router.requests) == 1
    assert result.tool_outcomes[0].status is ToolOutcomeStatus.DENIED

    messages = agent.working_memory.get(
        f"external-denied-{approval_id}",
        "messages",
    )
    assert [message["role"] for message in messages] == ["user"]


def test_external_tool_executes_with_matching_owner_approval():
    executed = []

    def handler(payload):
        executed.append(payload["path"])
        return {"read": payload["path"]}

    factory, approvals, workspace = make_runtime(
        handler,
        external=True,
    )

    normalized_payload = {
        "path": str(Path(workspace) / "notes.txt"),
    }
    token = approvals.issue(
        "owner",
        tool_name="workspace_read",
        capability="read",
        scope="project",
        workspace=workspace,
        payload=normalized_payload,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
    )

    router = QueueRouter([
        make_response(calls=[make_call()]),
        make_response("Approved resource read completed."),
    ])
    agent = SindenAgent(
        router=router,
        orchestration_factory=factory,
    )

    result = agent.run(
        "Read approved external notes.txt",
        session_id="external-approved",
        approval_id=token.token_id,
        trusted_identity=make_trusted_identity(workspace),
    )

    assert result.task.status is TaskStatus.SUCCEEDED
    assert result.orchestration_status is OrchestrationStatus.SUCCEEDED
    assert result.response is not None
    assert result.response.text == "Approved resource read completed."

    assert len(executed) == 1
    assert Path(executed[0]) == Path(workspace) / "notes.txt"
    assert len(router.requests) == 2
    assert result.tool_outcomes[0].status is ToolOutcomeStatus.COMPLETED
