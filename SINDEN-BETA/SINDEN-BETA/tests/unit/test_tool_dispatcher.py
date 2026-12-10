from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from sinden.llm import ToolCall, ToolDefinition
from sinden.security import (
    ApprovalManager,
    AuditLogger,
    ExecutionScope,
    OwnerAuthority,
    SecurityGate,
    SecurityPolicy,
)
from sinden.tools import (
    ToolDispatcher,
    ToolExecutor,
    ToolRegistry,
    ToolSpec,
)


def setup_dispatcher(
    handler=None,
    *,
    external=False,
    authority=True,
):
    workspace = str(Path.cwd().resolve())
    audit = AuditLogger()

    policy = SecurityPolicy(
        allowed_tools=("workspace_read",),
        authorized_workspaces=(workspace,),
    )

    owner = OwnerAuthority("owner", audit)

    if authority:
        owner.grant(
            "owner",
            "read",
            "project",
            datetime.now(timezone.utc) + timedelta(minutes=10),
        )

    approvals = ApprovalManager("owner")
    gate = SecurityGate(policy, owner, approvals, audit)
    registry = ToolRegistry(policy)

    spec = ToolSpec(
        name="workspace_read",
        capability="read",
        description="Read test data",
        handler=handler or (
            lambda payload: {"read": payload["path"]}
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        external=external,
    )

    registry.register(spec)

    executor = ToolExecutor(registry, gate, audit)
    dispatcher = ToolDispatcher(executor)

    definition = ToolDefinition(
        name=spec.name,
        description=spec.description,
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    )

    return dispatcher, definition, approvals, audit


def make_call(path="notes.txt"):
    return ToolCall(
        id="call-1",
        name="workspace_read",
        arguments={"path": path},
    )


def project_scope():
    return ExecutionScope(
        "project",
        workspace=str(Path.cwd().resolve()),
    )


def test_dispatcher_executes_through_executor():
    dispatcher, definition, _, _ = setup_dispatcher()

    result = dispatcher.dispatch(
        make_call(),
        offered_tools=(definition,),
        requester_id="agent",
        scope=project_scope(),
    )

    assert result.succeeded
    assert result.call_id == "call-1"
    assert result.tool_name == "workspace_read"
    assert result.output == {
        "read": str(Path.cwd().resolve() / "notes.txt")
    }
    assert result.task_id


def test_unoffered_tool_is_rejected_before_execution():
    called = []

    dispatcher, _, _, _ = setup_dispatcher(
        handler=lambda payload: called.append(payload)
    )

    result = dispatcher.dispatch(
        make_call(),
        offered_tools=(),
        requester_id="agent",
        scope=project_scope(),
    )

    assert result.status == "denied"
    assert "not offered" in result.error
    assert called == []


def test_fabricated_tool_definition_is_rejected():
    called = []

    dispatcher, _, _, _ = setup_dispatcher(
        handler=lambda payload: called.append(payload)
    )

    fabricated = ToolDefinition(
        name="workspace_read",
        description="Different description",
        input_schema={"type": "object"},
    )

    result = dispatcher.dispatch(
        make_call(),
        offered_tools=(fabricated,),
        requester_id="agent",
        scope=project_scope(),
    )

    assert result.status == "denied"
    assert "does not match" in result.error
    assert called == []


def test_invalid_payload_is_denied_by_executor():
    called = []

    dispatcher, definition, _, _ = setup_dispatcher(
        handler=lambda payload: called.append(payload)
    )

    call = ToolCall(
        id="call-2",
        name="workspace_read",
        arguments={
            "path": "notes.txt",
            "requester_id": "owner",
        },
    )

    result = dispatcher.dispatch(
        call,
        offered_tools=(definition,),
        requester_id="agent",
        scope=project_scope(),
    )

    assert result.status == "denied"
    assert called == []


def test_missing_owner_authority_is_denied():
    called = []

    dispatcher, definition, _, _ = setup_dispatcher(
        handler=lambda payload: called.append(payload),
        authority=False,
    )

    result = dispatcher.dispatch(
        make_call(),
        offered_tools=(definition,),
        requester_id="agent",
        scope=project_scope(),
    )

    assert result.status == "denied"
    assert called == []


def test_external_tool_requires_approval():
    called = []

    dispatcher, definition, _, _ = setup_dispatcher(
        handler=lambda payload: called.append(payload),
        external=True,
    )

    result = dispatcher.dispatch(
        make_call(),
        offered_tools=(definition,),
        requester_id="agent",
        scope=project_scope(),
    )

    assert result.status == "denied"
    assert "approval" in result.error.lower()
    assert called == []


def test_handler_failure_is_returned_as_failed_result():
    def fail(payload):
        raise RuntimeError("test failure")

    dispatcher, definition, _, _ = setup_dispatcher(handler=fail)

    result = dispatcher.dispatch(
        make_call(),
        offered_tools=(definition,),
        requester_id="agent",
        scope=project_scope(),
    )

    assert result.status == "failed"
    assert "RuntimeError" in result.error


def test_dispatch_rejection_is_audited():
    dispatcher, _, _, audit = setup_dispatcher()

    result = dispatcher.dispatch(
        make_call(),
        offered_tools=(),
        requester_id="agent",
        scope=project_scope(),
    )

    assert result.audit_id is not None
    assert any(
        event["event"] == "tool_dispatch_rejected"
        for event in audit.list_events()
    )


def test_duplicate_offered_definitions_are_rejected():
    dispatcher, definition, _, _ = setup_dispatcher()

    result = dispatcher.dispatch(
        make_call(),
        offered_tools=(definition, definition),
        requester_id="agent",
        scope=project_scope(),
    )

    assert result.status == "denied"
    assert "Duplicate" in result.error


def test_dispatcher_rejects_invalid_trusted_context():
    dispatcher, definition, _, _ = setup_dispatcher()

    with pytest.raises(ValueError, match="requester"):
        dispatcher.dispatch(
            make_call(),
            offered_tools=(definition,),
            requester_id="",
            scope=project_scope(),
        )

    with pytest.raises(TypeError, match="ExecutionScope"):
        dispatcher.dispatch(
            make_call(),
            offered_tools=(definition,),
            requester_id="agent",
            scope="project",
        )


def test_dispatcher_rejects_non_tool_call():
    dispatcher, definition, _, _ = setup_dispatcher()

    with pytest.raises(TypeError, match="ToolCall"):
        dispatcher.dispatch(
            {"name": "workspace_read"},
            offered_tools=(definition,),
            requester_id="agent",
            scope=project_scope(),
        )
