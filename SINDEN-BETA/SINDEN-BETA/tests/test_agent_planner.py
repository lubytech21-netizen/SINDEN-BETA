from datetime import datetime, timedelta, timezone

from sinden_beta.agent.authority import OwnerAuthority
from sinden_beta.agent.planner import SindenPlanner


def test_planner_accepts_authorized_capability():
    authority = OwnerAuthority("owner")
    authority.grant(
        "owner",
        "workspace_execute",
        "project",
        datetime.now(timezone.utc) + timedelta(hours=1),
    )

    planner = SindenPlanner(authority=authority)
    result = planner.plan(
        "Inspect project workspace",
        required_capabilities=["workspace_execute"],
    )

    assert result["authorization"]["workspace_execute"] is True
    assert result["denied_capabilities"] == []
    assert result["execution"] == "not_started"


def test_planner_rejects_missing_authority():
    planner = SindenPlanner()
    result = planner.plan(
        "Inspect project workspace",
        required_capabilities=["workspace_execute"],
    )

    assert result["authorization"]["workspace_execute"] is False
    assert "workspace_execute" in result["denied_capabilities"]


def test_planner_rejects_empty_goal():
    planner = SindenPlanner()

    try:
        planner.plan(" ")
    except ValueError:
        return

    raise AssertionError("Empty goal should be rejected.")
