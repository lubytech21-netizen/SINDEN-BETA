from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone, tzinfo

import pytest

from sinden.security import (
    ApprovalManager, AuditLogger, ExecutionScope,
    OwnerAuthority, SecurityGate, SecurityPolicy,
)


def future():
    return datetime.now(timezone.utc) + timedelta(minutes=5)


def test_authority_grant_and_revoke():
    auth = OwnerAuthority("owner")
    grant = auth.grant("owner", "read", "project", future())
    assert auth.authorize("read", "project")
    assert auth.revoke("owner", grant.grant_id)
    assert not auth.authorize("read", "project")


def test_non_owner_cannot_grant():
    auth = OwnerAuthority("owner")
    with pytest.raises(PermissionError):
        auth.grant("worker", "read", "project", future())


def test_policy_rejects_unknown_tool():
    with pytest.raises(PermissionError):
        SecurityPolicy().validate_tool("unknown")


def test_policy_rejects_shell():
    with pytest.raises(PermissionError, match="Shell"):
        SecurityPolicy().validate_tool(
            "workspace_execute", requires_shell=True
        )


def test_policy_rejects_unrestricted_network():
    with pytest.raises(PermissionError, match="network"):
        SecurityPolicy().validate_tool(
            "workspace_read", requires_network=True
        )


def test_workspace_is_confined_to_authorized_root(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    inside = root / "project"
    inside.mkdir()
    outside = tmp_path / "other"
    outside.mkdir()

    policy = SecurityPolicy(authorized_workspaces=(str(root),))
    assert policy.validate_workspace(str(inside)) == inside.resolve()

    with pytest.raises(PermissionError):
        policy.validate_workspace(str(outside))


def test_target_requires_allowlist():
    policy = SecurityPolicy(authorized_targets=("lab.local",))
    policy.validate_target("lab.local")
    with pytest.raises(PermissionError):
        policy.validate_target("unknown.local")


def test_approval_is_single_use():
    manager = ApprovalManager("owner")
    payload = {"path": "notes.txt", "operation": "write"}
    token = manager.issue(
        "owner", tool_name="workspace_write", capability="write",
        scope="project", payload=payload, expires_at=future(),
    )

    assert manager.consume(
        token.token_id, tool_name="workspace_write",
        capability="write", scope="project", payload=payload,
    )

    with pytest.raises(PermissionError, match="already used"):
        manager.consume(
            token.token_id, tool_name="workspace_write",
            capability="write", scope="project", payload=payload,
        )


def test_approval_is_bound_to_payload():
    manager = ApprovalManager("owner")
    token = manager.issue(
        "owner", tool_name="workspace_write", capability="write",
        scope="project", payload={"path": "a"}, expires_at=future(),
    )

    with pytest.raises(PermissionError, match="does not match"):
        manager.consume(
            token.token_id, tool_name="workspace_write",
            capability="write", scope="project", payload={"path": "b"},
        )


def test_non_owner_cannot_issue_approval():
    manager = ApprovalManager("owner")
    with pytest.raises(PermissionError):
        manager.issue(
            "worker", tool_name="workspace_write", capability="write",
            scope="project", payload={}, expires_at=future(),
        )


def test_gate_denies_without_grant():
    policy = SecurityPolicy()
    audit = AuditLogger()
    gate = SecurityGate(
        policy, OwnerAuthority("owner"), ApprovalManager("owner"), audit
    )

    decision = gate.check(
        requester_id="agent", tool_name="retrieve_context",
        capability="read", scope=ExecutionScope("project"), payload={},
    )

    assert not decision.allowed
    assert audit.list_events()[-1]["event"] == "security_denied"


def test_gate_allows_authorized_action():
    policy = SecurityPolicy()
    audit = AuditLogger()
    authority = OwnerAuthority("owner")
    authority.grant("owner", "read", "project", future())
    gate = SecurityGate(
        policy, authority, ApprovalManager("owner"), audit
    )

    decision = gate.check(
        requester_id="agent", tool_name="retrieve_context",
        capability="read", scope=ExecutionScope("project"), payload={},
    )

    assert decision.allowed
    assert audit.list_events()[-1]["event"] == "security_allowed"


def test_gate_requires_approval_for_external_action(tmp_path):
    policy = SecurityPolicy(authorized_workspaces=(str(tmp_path),))
    authority = OwnerAuthority("owner")
    authority.grant("owner", "write", "project", future())
    approvals = ApprovalManager("owner")
    gate = SecurityGate(policy, authority, approvals)

    args = dict(
        requester_id="agent", tool_name="workspace_write",
        capability="write", scope=ExecutionScope("project", workspace=str(tmp_path)),
        payload={"path": "report.txt"}, external=True,
    )

    assert not gate.check(**args).allowed

    canonical_workspace = str(tmp_path.resolve())
    canonical_payload = {
        "path": str(tmp_path.resolve() / "report.txt"),
    }
    token = approvals.issue(
        "owner", tool_name="workspace_write", capability="write",
        scope="project", payload=canonical_payload, expires_at=future(),
        workspace=canonical_workspace,
    )
    assert gate.check(**args, approval_id=token.token_id).allowed

@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_approval_rejects_non_finite_json_numbers(value):
    manager = ApprovalManager("owner")

    with pytest.raises(ValueError, match="JSON serializable"):
        manager.issue(
            "owner",
            tool_name="workspace_write",
            capability="write",
            scope="project",
            payload={"value": value},
            expires_at=future(),
        )


def test_approval_rejects_non_string_nested_json_keys():
    manager = ApprovalManager("owner")

    with pytest.raises(ValueError, match="JSON serializable"):
        manager.issue(
            "owner",
            tool_name="workspace_write",
            capability="write",
            scope="project",
            payload={"nested": {123: "invalid"}},
            expires_at=future(),
        )


def test_approval_rejects_timezone_without_valid_offset():
    class InvalidTimezone(tzinfo):
        def utcoffset(self, dt):
            return None

        def dst(self, dt):
            return None

    manager = ApprovalManager("owner")
    invalid_expiry = datetime(2030, 1, 1, tzinfo=InvalidTimezone())

    with pytest.raises(ValueError, match="timezone-aware|UTC offset"):
        manager.issue(
            "owner",
            tool_name="workspace_write",
            capability="write",
            scope="project",
            payload={},
            expires_at=invalid_expiry,
        )


def test_approval_token_can_only_be_consumed_once_concurrently():
    manager = ApprovalManager("owner")
    payload = {"path": "notes.txt"}

    token = manager.issue(
        "owner",
        tool_name="workspace_write",
        capability="write",
        scope="project",
        payload=payload,
        expires_at=future(),
    )

    def attempt_consume(_):
        try:
            return manager.consume(
                token.token_id,
                tool_name="workspace_write",
                capability="write",
                scope="project",
                payload=payload,
            )
        except PermissionError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(attempt_consume, range(8)))

    assert results.count(True) == 1
    assert results.count(False) == 7

# Stage 2B: owner identity and global delegation security tests.

def test_gate_rejects_mismatched_owner_authority():
    with pytest.raises(ValueError, match="same owner"):
        SecurityGate(
            SecurityPolicy(owner_id="owner_A"),
            OwnerAuthority("owner_B"),
            ApprovalManager("owner_A"),
        )


def test_gate_rejects_mismatched_owner_approval():
    with pytest.raises(ValueError, match="same owner"):
        SecurityGate(
            SecurityPolicy(owner_id="owner_A"),
            OwnerAuthority("owner_A"),
            ApprovalManager("owner_B"),
        )


def test_authority_owner_is_immutable():
    authority = OwnerAuthority("owner")

    with pytest.raises(AttributeError):
        authority.owner_id = "attacker"

    with pytest.raises(AttributeError):
        authority._owner_id = "attacker"


def test_approval_manager_owner_is_immutable():
    manager = ApprovalManager("owner")

    with pytest.raises(AttributeError):
        manager.owner_id = "attacker"

    with pytest.raises(AttributeError):
        manager._owner_id = "attacker"


def test_policy_normalizes_owner_id():
    policy = SecurityPolicy(owner_id=" owner ")
    assert policy.owner_id == "owner"


def test_policy_rejects_non_string_owner_id():
    with pytest.raises(ValueError, match="Owner ID"):
        SecurityPolicy(owner_id=123)


def test_authority_rejects_timezone_without_valid_offset():
    class InvalidTimezone(tzinfo):
        def utcoffset(self, dt):
            return None

        def dst(self, dt):
            return None

    authority = OwnerAuthority("owner")
    expiry = datetime(2030, 1, 1, tzinfo=InvalidTimezone())

    with pytest.raises(ValueError, match="timezone-aware|UTC offset"):
        authority.grant("owner", "write", "project", expiry)


def test_authority_rolls_back_grant_when_audit_fails(monkeypatch):
    audit = AuditLogger()
    authority = OwnerAuthority("owner", audit)

    def fail_audit(*args, **kwargs):
        raise RuntimeError("audit unavailable")

    monkeypatch.setattr(audit, "record", fail_audit)

    with pytest.raises(RuntimeError, match="audit unavailable"):
        authority.grant("owner", "write", "project", future())

    assert authority.list_grants() == []


def test_global_delegation_allows_multiple_agents_with_shared_grant():
    policy = SecurityPolicy()
    audit = AuditLogger()
    authority = OwnerAuthority("owner", audit)
    approvals = ApprovalManager("owner")

    authority.grant("owner", "read", "project", future())
    gate = SecurityGate(policy, authority, approvals, audit)

    for agent in ("agent_A", "agent_B", "agent_C"):
        decision = gate.check(
            requester_id=agent,
            tool_name="retrieve_context",
            capability="read",
            scope=ExecutionScope("project"),
            payload={},
        )
        assert decision.allowed



# STAGE2C_RESOURCE_BOUNDARY_TESTS

def test_resource_path_rejects_parent_traversal(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    policy = SecurityPolicy(authorized_workspaces=(str(root),))

    with pytest.raises(PermissionError, match="traversal"):
        policy.validate_resource_path(str(root), "../outside.txt")


def test_resource_path_rejects_absolute_path_outside_workspace(tmp_path):
    root = tmp_path / "workspace"
    outside = tmp_path / "outside.txt"
    root.mkdir()
    outside.write_text("outside")
    policy = SecurityPolicy(authorized_workspaces=(str(root),))

    with pytest.raises(PermissionError, match="outside"):
        policy.validate_resource_path(str(root), str(outside))


def test_resource_path_preserves_symlink_for_filesystem_validation(tmp_path):
    root = tmp_path / "workspace"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "escape").symlink_to(outside, target_is_directory=True)

    policy = SecurityPolicy(authorized_workspaces=(str(root),))

    result = policy.validate_resource_path(str(root), "escape/secret.txt")

    assert result == root / "escape" / "secret.txt"
    assert result.is_relative_to(root)
    assert result != outside / "secret.txt"


def test_resource_path_returns_canonical_path(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    policy = SecurityPolicy(authorized_workspaces=(str(root),))

    result = policy.validate_resource_path(str(root), "notes.txt")

    assert result == (root / "notes.txt").resolve()

def test_resource_path_rejects_null_byte(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    policy = SecurityPolicy(authorized_workspaces=(str(root),))

    with pytest.raises(PermissionError, match="null byte"):
        policy.validate_resource_path(str(root), "notes\x00.txt")



def test_approval_cannot_be_replayed_across_workspaces(tmp_path):
    workspace_a = tmp_path / "workspace_a"
    workspace_b = tmp_path / "workspace_b"
    workspace_a.mkdir()
    workspace_b.mkdir()

    policy = SecurityPolicy(
        authorized_workspaces=(str(tmp_path),),
    )
    authority = OwnerAuthority("owner")
    authority.grant("owner", "write", "project", future())
    approvals = ApprovalManager("owner")
    gate = SecurityGate(policy, authority, approvals)

    payload_a = {
        "path": str(workspace_a.resolve() / "report.txt"),
    }
    token = approvals.issue(
        "owner",
        tool_name="workspace_write",
        capability="write",
        scope="project",
        workspace=str(workspace_a.resolve()),
        payload=payload_a,
        expires_at=future(),
    )

    decision = gate.check(
        requester_id="agent",
        tool_name="workspace_write",
        capability="write",
        scope=ExecutionScope(
            "project",
            workspace=str(workspace_b),
        ),
        payload={"path": "report.txt"},
        destructive=True,
        approval_id=token.token_id,
    )

    assert not decision.allowed
    assert "does not match" in decision.reason


def test_policy_freezes_mutable_configuration_collections(tmp_path):
    allowed_tools = ["workspace_read"]
    authorized_workspaces = [str(tmp_path)]
    authorized_targets = ["lab.local"]

    policy = SecurityPolicy(
        allowed_tools=allowed_tools,
        authorized_workspaces=authorized_workspaces,
        authorized_targets=authorized_targets,
    )

    allowed_tools.append("workspace_execute")
    authorized_workspaces.append("/tmp/attacker")
    authorized_targets.append("attacker.local")

    assert policy.allowed_tools == ("workspace_read",)
    assert policy.authorized_workspaces == (str(tmp_path),)
    assert policy.authorized_targets == ("lab.local",)


def test_policy_configuration_collections_are_immutable():
    policy = SecurityPolicy(
        allowed_tools=["workspace_read"],
        authorized_workspaces=["/tmp/workspace"],
        authorized_targets=["lab.local"],
    )

    assert isinstance(policy.allowed_tools, tuple)
    assert isinstance(policy.authorized_workspaces, tuple)
    assert isinstance(policy.authorized_targets, tuple)

    with pytest.raises(AttributeError):
        policy.allowed_tools.append("workspace_execute")


@pytest.mark.parametrize(
    "field_name",
    [
        "allowed_tools",
        "authorized_workspaces",
        "authorized_targets",
    ],
)
@pytest.mark.parametrize(
    "invalid_value",
    [
        "workspace_read",
        ["valid", ""],
        ["valid", 123],
        [None],
        123,
    ],
)
def test_policy_rejects_invalid_collection_values(
    field_name,
    invalid_value,
):
    with pytest.raises(ValueError):
        SecurityPolicy(**{field_name: invalid_value})


@pytest.mark.parametrize(
    "field_name",
    [
        "require_approval_for_external_actions",
        "require_approval_for_destructive_actions",
        "allow_shell",
        "allow_unrestricted_network",
        "audit_required",
    ],
)
@pytest.mark.parametrize("invalid_value", [0, 1, "true", None, [], {}])
def test_policy_rejects_non_boolean_security_flags(
    field_name,
    invalid_value,
):
    with pytest.raises(ValueError, match="must be boolean"):
        SecurityPolicy(**{field_name: invalid_value})


# Internal SINDEN agent membership enforcement.

from sinden.agent.registry import InternalAgentRegistry


def make_internal_gate():
    registry = InternalAgentRegistry()
    authority = OwnerAuthority("owner")
    authority.grant("owner", "read", "project", future())
    audit = AuditLogger()

    gate = SecurityGate(
        SecurityPolicy(),
        authority,
        ApprovalManager("owner"),
        audit,
        agent_registry=registry,
        require_internal_agent=True,
    )
    return gate, registry, audit


def check_internal_agent(gate, agent_id, requester_id="authenticated-user"):
    return gate.check(
        requester_id=requester_id,
        agent_id=agent_id,
        tool_name="retrieve_context",
        capability="read",
        scope=ExecutionScope("project"),
        payload={},
    )


def test_gate_allows_active_internal_agent():
    gate, registry, audit = make_internal_gate()
    registry.register("agent-alpha")

    decision = check_internal_agent(gate, "agent-alpha")

    assert decision.allowed
    event = audit.list_events()[-1]
    assert event["event"] == "security_allowed"
    assert event["requester_id"] == "authenticated-user"
    assert event["agent_id"] == "agent-alpha"


def test_gate_denies_unknown_internal_agent():
    gate, _, audit = make_internal_gate()

    decision = check_internal_agent(gate, "unknown-agent")

    assert not decision.allowed
    assert "not registered or is inactive" in decision.reason
    event = audit.list_events()[-1]
    assert event["event"] == "security_denied"
    assert event["requester_id"] == "authenticated-user"
    assert event["agent_id"] == "unknown-agent"


def test_gate_denies_revoked_internal_agent():
    gate, registry, audit = make_internal_gate()
    registry.register("agent-revoked")
    registry.revoke("agent-revoked")

    decision = check_internal_agent(gate, "agent-revoked")

    assert not decision.allowed
    assert "not registered or is inactive" in decision.reason
    assert audit.list_events()[-1]["event"] == "security_denied"


def test_gate_requires_internal_agent_identity():
    gate, _, audit = make_internal_gate()

    decision = check_internal_agent(gate, None)

    assert not decision.allowed
    assert "identity is required" in decision.reason
    assert audit.list_events()[-1]["event"] == "security_denied"


def test_multiple_internal_agents_share_global_owner_grant():
    gate, registry, audit = make_internal_gate()
    registry.register("agent-alpha")
    registry.register("agent-beta")

    alpha = check_internal_agent(gate, "agent-alpha")
    beta = check_internal_agent(gate, "agent-beta")

    assert alpha.allowed
    assert beta.allowed

    allowed_events = [
        event for event in audit.list_events()
        if event["event"] == "security_allowed"
    ]
    assert [event["agent_id"] for event in allowed_events] == [
        "agent-alpha",
        "agent-beta",
    ]
    assert all(
        event["requester_id"] == "authenticated-user"
        for event in allowed_events
    )


def test_agent_identity_does_not_replace_requester_identity():
    gate, registry, audit = make_internal_gate()
    registry.register("agent-alpha")

    decision = check_internal_agent(
        gate,
        "agent-alpha",
        requester_id="",
    )

    assert not decision.allowed
    assert "Requester identity is required" in decision.reason
    assert audit.list_events()[-1]["event"] == "security_denied"


def test_internal_agent_enforcement_requires_registry():
    with pytest.raises(ValueError, match="requires an agent registry"):
        SecurityGate(
            SecurityPolicy(),
            OwnerAuthority("owner"),
            ApprovalManager("owner"),
            require_internal_agent=True,
        )
