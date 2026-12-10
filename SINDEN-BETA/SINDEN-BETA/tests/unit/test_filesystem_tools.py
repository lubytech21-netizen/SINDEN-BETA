import os

import pytest

from sinden.tools.filesystem import WorkspaceFilesystem


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    return root, WorkspaceFilesystem(root)


def test_read_file_inside_workspace(workspace):
    root, filesystem = workspace
    (root / "notes.txt").write_text("hello", encoding="utf-8")

    result = filesystem.read({"path": str(root / "notes.txt")})

    assert result["content"] == "hello"


def test_write_file_inside_workspace(workspace):
    root, filesystem = workspace

    result = filesystem.write({
        "path": str(root / "notes.txt"),
        "content": "SINDEN",
    })

    assert (root / "notes.txt").read_text(encoding="utf-8") == "SINDEN"
    assert result["bytes_written"] == 6


def test_write_creates_new_file_with_restricted_permissions(workspace):
    root, filesystem = workspace
    path = root / "new.txt"

    filesystem.write({"path": str(path), "content": "new"})

    assert path.read_text(encoding="utf-8") == "new"
    assert path.stat().st_mode & 0o777 == 0o600


def test_atomic_write_failure_preserves_original_and_cleans_temp(
    workspace, monkeypatch
):
    root, filesystem = workspace
    path = root / "important.txt"
    path.write_text("original-content", encoding="utf-8")

    real_write = os.write
    calls = 0

    def fail_after_partial_write(fd, data):
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_write(fd, data[:2])
        raise OSError("simulated write failure")

    monkeypatch.setattr(os, "write", fail_after_partial_write)

    with pytest.raises(OSError, match="simulated write failure"):
        filesystem.write({
            "path": str(path),
            "content": "replacement-content",
        })

    assert path.read_text(encoding="utf-8") == "original-content"
    assert sorted(item.name for item in root.iterdir()) == ["important.txt"]


def test_atomic_write_replaces_existing_file_with_restricted_permissions(
    workspace,
):
    root, filesystem = workspace
    path = root / "existing.txt"
    path.write_text("old", encoding="utf-8")
    path.chmod(0o644)

    result = filesystem.write({
        "path": str(path),
        "content": "replacement",
    })

    assert path.read_text(encoding="utf-8") == "replacement"
    assert path.stat().st_mode & 0o777 == 0o600
    assert result["bytes_written"] == len(b"replacement")
    assert sorted(item.name for item in root.iterdir()) == ["existing.txt"]



def test_atomic_replace_does_not_follow_racing_symlink(
    workspace, tmp_path, monkeypatch
):
    root, filesystem = workspace
    target = root / "target.txt"
    outside = tmp_path / "outside.txt"

    target.write_text("old", encoding="utf-8")
    outside.write_text("protected", encoding="utf-8")

    real_replace = os.replace
    injected = False

    def race_replace(src, dst, **kwargs):
        nonlocal injected
        if not injected:
            injected = True
            os.unlink(dst, dir_fd=kwargs["dst_dir_fd"])
            os.symlink(outside, dst, dir_fd=kwargs["dst_dir_fd"])
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(os, "replace", race_replace)

    filesystem.write({
        "path": str(target),
        "content": "replacement",
    })

    assert target.read_text(encoding="utf-8") == "replacement"
    assert outside.read_text(encoding="utf-8") == "protected"
    assert not target.is_symlink()


def test_atomic_replace_does_not_modify_racing_hardlink(
    workspace, tmp_path, monkeypatch
):
    root, filesystem = workspace
    target = root / "target.txt"
    outside = tmp_path / "outside.txt"

    target.write_text("old", encoding="utf-8")
    outside.write_text("protected", encoding="utf-8")

    real_replace = os.replace
    injected = False

    def race_replace(src, dst, **kwargs):
        nonlocal injected
        if not injected:
            injected = True
            os.unlink(dst, dir_fd=kwargs["dst_dir_fd"])
            os.link(outside, dst, dst_dir_fd=kwargs["dst_dir_fd"])
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(os, "replace", race_replace)

    filesystem.write({
        "path": str(target),
        "content": "replacement",
    })

    assert target.read_text(encoding="utf-8") == "replacement"
    assert outside.read_text(encoding="utf-8") == "protected"
    assert outside.stat().st_nlink == 1


def test_rejects_relative_path(workspace):
    _, filesystem = workspace

    with pytest.raises(PermissionError, match="absolute"):
        filesystem.read({"path": "notes.txt"})


def test_rejects_parent_traversal(workspace):
    root, filesystem = workspace

    with pytest.raises(PermissionError):
        filesystem.read({"path": str(root / ".." / "outside.txt")})


def test_rejects_absolute_path_outside_workspace(workspace, tmp_path):
    _, filesystem = workspace
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    with pytest.raises(PermissionError, match="outside"):
        filesystem.read({"path": str(outside)})


def test_rejects_symlink_file_on_read(workspace, tmp_path):
    root, filesystem = workspace
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    link = root / "link.txt"
    link.symlink_to(outside)

    with pytest.raises(OSError):
        filesystem.read({"path": str(link)})


def test_rejects_symlink_file_on_write(workspace, tmp_path):
    root, filesystem = workspace
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    link = root / "link.txt"
    link.symlink_to(outside)

    with pytest.raises(OSError):
        filesystem.write({"path": str(link), "content": "overwrite"})

    assert outside.read_text(encoding="utf-8") == "secret"


def test_rejects_symlink_intermediate_directory(workspace, tmp_path):
    root, filesystem = workspace
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    (root / "linked").symlink_to(outside, target_is_directory=True)

    with pytest.raises(OSError):
        filesystem.read({"path": str(root / "linked" / "secret.txt")})


def test_rejects_directory_as_file(workspace):
    root, filesystem = workspace
    directory = root / "folder"
    directory.mkdir()

    with pytest.raises(OSError):
        filesystem.read({"path": str(directory)})


def test_rejects_file_over_read_limit(workspace):
    root, _ = workspace
    filesystem = WorkspaceFilesystem(root, max_bytes=4)
    path = root / "large.txt"
    path.write_text("12345", encoding="utf-8")

    with pytest.raises(PermissionError, match="limit"):
        filesystem.read({"path": str(path)})


def test_rejects_content_over_write_limit(workspace):
    root, _ = workspace
    filesystem = WorkspaceFilesystem(root, max_bytes=4)

    with pytest.raises(PermissionError, match="limit"):
        filesystem.write({"path": str(root / "large.txt"), "content": "12345"})


def test_rejects_hard_linked_file_on_write(workspace, tmp_path):
    root, filesystem = workspace
    original = root / "original.txt"
    linked = root / "linked.txt"
    original.write_text("protected", encoding="utf-8")
    try:
        os.link(original, linked)
    except (OSError, NotImplementedError):
        pytest.skip("Hard links are unavailable on this filesystem.")

    with pytest.raises(PermissionError, match="hard links"):
        filesystem.write({"path": str(linked), "content": "changed"})

    assert original.read_text(encoding="utf-8") == "protected"


def test_rejects_unexpected_payload_fields(workspace):
    _, filesystem = workspace

    with pytest.raises(ValueError):
        filesystem.read({"path": "/tmp/file", "extra": True})

    with pytest.raises(ValueError):
        filesystem.write({
            "path": "/tmp/file",
            "content": "data",
            "extra": True,
        })


def test_rejects_non_string_content(workspace):
    root, filesystem = workspace

    with pytest.raises(ValueError, match="string"):
        filesystem.write({"path": str(root / "file.txt"), "content": 123})


# STAGE2F_INTEGRATION_TESTS

from datetime import datetime, timedelta, timezone

from sinden.security import (
    ApprovalManager,
    AuditLogger,
    ExecutionScope,
    OwnerAuthority,
    SecurityGate,
    SecurityPolicy,
)
from sinden.tools import ToolExecutor, ToolRegistry
from sinden.tools.filesystem import register_workspace_filesystem


def make_filesystem_executor(root):
    audit = AuditLogger()
    policy = SecurityPolicy(
        allowed_tools=("workspace_read", "workspace_write"),
        authorized_workspaces=(str(root),),
    )
    authority = OwnerAuthority("owner", audit)
    expiry = datetime.now(timezone.utc) + timedelta(minutes=10)

    authority.grant("owner", "read", "project", expiry)
    authority.grant("owner", "write", "project", expiry)

    approvals = ApprovalManager("owner")
    gate = SecurityGate(policy, authority, approvals, audit)
    registry = ToolRegistry(policy)

    filesystem = WorkspaceFilesystem(root)
    registered = register_workspace_filesystem(registry, filesystem)
    executor = ToolExecutor(registry, gate, audit)

    scope = ExecutionScope("project", workspace=str(root))
    return executor, approvals, audit, scope, registered


def test_registration_adds_read_and_write_tools(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()

    executor, _, _, _, registered = make_filesystem_executor(root)

    assert registered == ("workspace_read", "workspace_write")
    assert executor.registry.get("workspace_read").capability == "read"
    assert executor.registry.get("workspace_write").capability == "write"
    assert executor.registry.get("workspace_write").destructive is True


def test_registered_read_runs_through_security_gate(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "notes.txt").write_text("SINDEN", encoding="utf-8")

    executor, _, audit, scope, _ = make_filesystem_executor(root)

    result = executor.execute(
        requester_id="agent",
        tool_name="workspace_read",
        payload={"path": "notes.txt"},
        scope=scope,
    )

    assert result.status == "completed"
    assert result.output["content"] == "SINDEN"
    assert any(
        event["event"] == "security_allowed"
        for event in audit.list_events()
    )


def test_registered_write_requires_matching_owner_approval(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()

    executor, approvals, _, scope, _ = make_filesystem_executor(root)
    payload = {"path": "new.txt", "content": "SINDEN"}

    denied = executor.execute(
        requester_id="agent",
        tool_name="workspace_write",
        payload=payload,
        scope=scope,
    )

    assert denied.status == "denied"
    assert not (root / "new.txt").exists()

    token = approvals.issue(
        "owner",
        tool_name="workspace_write",
        capability="write",
        scope="project",
        workspace=str(root.resolve()),
        payload={
            "path": str(root.resolve() / "new.txt"),
            "content": "SINDEN",
        },
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
    )

    allowed = executor.execute(
        requester_id="agent",
        tool_name="workspace_write",
        payload=payload,
        scope=scope,
        approval_id=token.token_id,
    )

    assert allowed.status == "completed"
    assert (root / "new.txt").read_text(encoding="utf-8") == "SINDEN"


def test_registered_write_rejects_approval_for_different_payload(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()

    executor, approvals, _, scope, _ = make_filesystem_executor(root)

    approved_payload = {"path": "approved.txt", "content": "approved"}
    changed_payload = {"path": "changed.txt", "content": "changed"}

    token = approvals.issue(
        "owner",
        tool_name="workspace_write",
        capability="write",
        scope="project",
        workspace=str(root.resolve()),
        payload={
            "path": str(root.resolve() / "approved.txt"),
            "content": "approved",
        },
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
    )

    result = executor.execute(
        requester_id="agent",
        tool_name="workspace_write",
        payload=changed_payload,
        scope=scope,
        approval_id=token.token_id,
    )

    assert result.status == "denied"
    assert not (root / "changed.txt").exists()


def test_registered_write_approval_is_single_use(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()

    executor, approvals, _, scope, _ = make_filesystem_executor(root)
    payload = {"path": "once.txt", "content": "one use"}

    token = approvals.issue(
        "owner",
        tool_name="workspace_write",
        capability="write",
        scope="project",
        workspace=str(root.resolve()),
        payload={
            "path": str(root.resolve() / "once.txt"),
            "content": "one use",
        },
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
    )

    first = executor.execute(
        requester_id="agent",
        tool_name="workspace_write",
        payload=payload,
        scope=scope,
        approval_id=token.token_id,
    )
    second = executor.execute(
        requester_id="agent",
        tool_name="workspace_write",
        payload=payload,
        scope=scope,
        approval_id=token.token_id,
    )

    assert first.status == "completed"
    assert second.status == "denied"
