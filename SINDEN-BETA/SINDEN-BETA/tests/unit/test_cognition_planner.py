import pytest

from sinden.cognition.planner import Planner


class TestPolicy:
    max_plan_steps = 32
    allowed = {"workspace_read", "security_audit"}

    def validate_tool(self, name):
        if name not in self.allowed:
            raise PermissionError("Not allowlisted")


class TestAuthority:
    def authorize(self, capability, scope):
        return capability == "workspace_read" and scope == "project"


def test_planner_builds_structured_plan():
    plan = Planner(TestPolicy(), TestAuthority()).plan(
        "Inspect workspace",
        ["workspace_read"],
    )
    assert plan.agent == "SINDEN"
    assert len(plan.steps) == 4
    assert plan.authorization["workspace_read"] is True
    assert plan.denied_capabilities == ()


def test_planner_denies_capability_outside_allowlist():
    plan = Planner(TestPolicy(), TestAuthority()).plan(
        "Inspect system",
        ["unlisted_tool"],
    )
    assert plan.authorization["unlisted_tool"] is False
    assert "unlisted_tool" in plan.denied_capabilities


def test_planner_denies_capability_without_authority():
    plan = Planner(TestPolicy()).plan("Read workspace", ["workspace_read"])
    assert plan.authorization["workspace_read"] is False


def test_planner_rejects_empty_goal():
    with pytest.raises(ValueError):
        Planner().plan("  ")


def test_planner_serializes_plan():
    data = Planner().plan("Test").to_dict()
    assert data["agent"] == "SINDEN"
    assert data["execution"] == "not_started"
