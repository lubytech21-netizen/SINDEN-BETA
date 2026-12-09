from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from sinden.security import (
    ApprovalManager,
    AuditLogger,
    ExecutionScope,
    OwnerAuthority,
    SecurityGate,
    SecurityPolicy,
)
from sinden.tools import ToolExecutor, ToolRegistry, ToolSpec


def setup_executor(handler=None, external=False, destructive=False):
    workspace = str(Path.cwd())
    audit = AuditLogger()
    policy = SecurityPolicy(
        allowed_tools=("workspace_read",),
        authorized_workspaces=(workspace,),
    )
    authority = OwnerAuthority("owner", audit)
    authority.grant(
        "owner",
        "read",
        "project",
        datetime.now(timezone.utc) + timedelta(minutes=10),
    )
    approvals = ApprovalManager("owner")
    gate = SecurityGate(policy, authority, approvals, audit)
    registry = ToolRegistry(policy)

    spec = ToolSpec(
        name="workspace_read",
        capability="read",
        description="Read test data",
        handler=handler or (lambda payload: {"read": payload["path"]}),
        input_schema={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
        external=external,
        destructive=destructive,
    )
    registry.register(spec)

    executor = ToolExecutor(registry, gate, audit)
    return executor, approvals, audit


def project_scope():
    return ExecutionScope("project", workspace=str(Path.cwd()))


def test_authorized_tool_executes():
    executor, _, _ = setup_executor()

    result = executor.execute(
        requester_id="agent",
        tool_name="workspace_read",
        payload={"path": "notes.txt"},
        scope=project_scope(),
    )

    assert result.status == "completed"
    assert result.output == {"read": str(Path.cwd() / "notes.txt")}


def test_missing_authority_denies_execution():
    audit = AuditLogger()
    workspace = str(Path.cwd())
    policy = SecurityPolicy(
        allowed_tools=("workspace_read",),
        authorized_workspaces=(workspace,),
    )
    authority = OwnerAuthority("owner", audit)
    gate = SecurityGate(policy, authority, ApprovalManager("owner"), audit)
    registry = ToolRegistry(policy)
    registry.register(ToolSpec(
        name="workspace_read",
        capability="read",
        description="Read data",
        handler=lambda payload: "executed",
        input_schema={"type": "object"},
    ))
    executor = ToolExecutor(registry, gate, audit)

    result = executor.execute(
        requester_id="agent",
        tool_name="workspace_read",
        payload={"path": "notes.txt"},
        scope=project_scope(),
    )

    assert result.status == "denied"


def test_invalid_payload_never_reaches_handler():
    called = []
    executor, _, _ = setup_executor(
        handler=lambda payload: called.append(payload)
    )

    result = executor.execute(
        requester_id="agent",
        tool_name="workspace_read",
        payload={"unexpected": True},
        scope=project_scope(),
    )

    assert result.status == "denied"
    assert called == []


def test_external_action_requires_owner_approval():
    executor, _, _ = setup_executor(external=True)

    result = executor.execute(
        requester_id="agent",
        tool_name="workspace_read",
        payload={"path": "notes.txt"},
        scope=project_scope(),
    )

    assert result.status == "denied"
    assert "approval" in result.error.lower()


def test_matching_approval_allows_external_action():
    executor, approvals, _ = setup_executor(external=True)
    payload = {"path": "notes.txt"}

    workspace = str(Path.cwd().resolve())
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

    result = executor.execute(
        requester_id="agent",
        tool_name="workspace_read",
        payload=payload,
        scope=project_scope(),
        approval_id=token.token_id,
    )

    assert result.status == "completed"


def test_handler_failure_is_recorded():
    def fail(payload):
        raise RuntimeError("test failure")

    executor, _, audit = setup_executor(handler=fail)

    result = executor.execute(
        requester_id="agent",
        tool_name="workspace_read",
        payload={"path": "notes.txt"},
        scope=project_scope(),
    )

    assert result.status == "failed"
    assert "RuntimeError" in result.error
    assert any(
        event["event"] == "tool_execution_failed"
        for event in audit.list_events()
    )


def test_unknown_tool_is_denied():
    executor, _, _ = setup_executor()

    result = executor.execute(
        requester_id="agent",
        tool_name="unknown",
        payload={},
        scope=project_scope(),
    )

    assert result.status == "denied"


def test_executor_requires_shared_audit_logger():
    audit = AuditLogger()
    policy = SecurityPolicy()
    authority = OwnerAuthority("owner", audit)
    gate = SecurityGate(policy, authority, ApprovalManager("owner"))

    with pytest.raises(ValueError, match="share one AuditLogger"):
        ToolExecutor(ToolRegistry(policy), gate, audit)


def test_payload_is_snapshotted_before_security_check(monkeypatch):
    executor, _, _ = setup_executor()
    payload = {"path": "notes.txt"}

    original_check = executor.security_gate.check

    def mutate_caller_payload_after_check(**kwargs):
        decision = original_check(**kwargs)
        payload["path"] = "tampered.txt"
        return decision

    monkeypatch.setattr(
        executor.security_gate,
        "check",
        mutate_caller_payload_after_check,
    )

    result = executor.execute(
        requester_id="agent",
        tool_name="workspace_read",
        payload=payload,
        scope=project_scope(),
    )

    assert result.status == "completed"
    assert result.output == {"read": str(Path.cwd() / "notes.txt")}
    assert payload["path"] == "tampered.txt"


# STAGE2C_EXECUTOR_BOUNDARY_TESTS

def test_executor_denies_parent_traversal_before_handler():
    called = []
    executor, _, _ = setup_executor(
        handler=lambda payload: called.append(payload)
    )

    result = executor.execute(
        requester_id="agent",
        tool_name="workspace_read",
        payload={"path": "../../etc/passwd"},
        scope=project_scope(),
    )

    assert result.status == "denied"
    assert called == []


def test_executor_passes_canonical_path_to_handler():
    executor, _, _ = setup_executor(handler=lambda payload: payload["path"])

    result = executor.execute(
        requester_id="agent",
        tool_name="workspace_read",
        payload={"path": "notes.txt"},
        scope=project_scope(),
    )

    assert result.status == "completed"
    assert result.output == str((Path.cwd() / "notes.txt").resolve())


def test_executor_denies_filesystem_tool_without_workspace():
    called = []
    executor, _, _ = setup_executor(
        handler=lambda payload: called.append(payload)
    )

    result = executor.execute(
        requester_id="agent",
        tool_name="workspace_read",
        payload={"path": "notes.txt"},
        scope=ExecutionScope("project"),
    )

    assert result.status == "denied"
    assert called == []
