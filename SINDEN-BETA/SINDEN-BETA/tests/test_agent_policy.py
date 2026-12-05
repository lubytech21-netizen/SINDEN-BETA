import pytest
from sinden_beta.agent.policy import AgentPolicy

def test_policy_rejects_unlisted_tool():
    policy = AgentPolicy()
    with pytest.raises(PermissionError):
        policy.validate_tool("shell")
