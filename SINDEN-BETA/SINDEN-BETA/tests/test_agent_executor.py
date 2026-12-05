from datetime import datetime, timedelta, timezone

from sinden_beta.agent.authority import OwnerAuthority
from sinden_beta.agent.executor import AutonomousExecutor
from sinden_beta.agent.policy import AgentPolicy


def make_executor():
    return AutonomousExecutor(
        AgentPolicy(),
        OwnerAuthority("owner"),
    )


def test_executor_runs_authorized_tool():
    executor = make_executor()
    authority = executor.authority

    authority.grant(
        "owner",
        "workspace_execute",
        "project",
        datetime.now(timezone.utc) + timedelta(hours=1),
    )

    executor.register_tool(
        "workspace_execute",
        "workspace_execute",
        lambda payload: {"ok": True},
    )

    result = executor.execute("workspace_execute", {})

    assert result.status == "completed"
    assert result.result == {"ok": True}


def test_executor_denies_missing_permission():
    executor = make_executor()
    called = []

    executor.register_tool(
        "workspace_execute",
        "workspace_execute",
        lambda payload: called.append(True),
    )

    result = executor.execute("workspace_execute", {})

    assert result.status == "denied"
    assert called == []


def test_executor_records_handler_failure():
    executor = make_executor()

    executor.authority.grant(
        "owner",
        "workspace_execute",
        "project",
        datetime.now(timezone.utc) + timedelta(hours=1),
    )

    def failing_handler(payload):
        raise RuntimeError("simulated failure")

    executor.register_tool(
        "workspace_execute",
        "workspace_execute",
        failing_handler,
    )

    result = executor.execute("workspace_execute", {})

    assert result.status == "failed"
    assert "simulated failure" in result.error
    assert len(executor.audit_log()) == 1
