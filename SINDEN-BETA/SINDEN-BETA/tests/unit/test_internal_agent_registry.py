import pytest

from sinden.agent.registry import AgentRecord, InternalAgentRegistry


def test_register_creates_active_agent():
    registry = InternalAgentRegistry()

    record = registry.register("sinden.primary")

    assert record == AgentRecord("sinden.primary", True)
    assert registry.is_registered("sinden.primary")
    assert registry.is_active("sinden.primary")


def test_register_normalizes_whitespace():
    registry = InternalAgentRegistry()

    record = registry.register("  sinden.primary  ")

    assert record.agent_id == "sinden.primary"
    assert registry.is_active("sinden.primary")


def test_duplicate_registration_is_rejected():
    registry = InternalAgentRegistry()
    registry.register("sinden.primary")

    with pytest.raises(ValueError, match="already registered"):
        registry.register("sinden.primary")


def test_revoked_agent_is_registered_but_inactive():
    registry = InternalAgentRegistry()
    registry.register("sinden.research")

    record = registry.revoke("sinden.research")

    assert record.active is False
    assert registry.is_registered("sinden.research")
    assert not registry.is_active("sinden.research")


def test_revocation_is_idempotent():
    registry = InternalAgentRegistry()
    registry.register("sinden.research")

    first = registry.revoke("sinden.research")
    second = registry.revoke("sinden.research")

    assert first == second


def test_unknown_agent_cannot_be_revoked():
    registry = InternalAgentRegistry()

    with pytest.raises(KeyError, match="Unknown agent"):
        registry.revoke("sinden.unknown")


def test_revoked_identity_cannot_be_registered_again():
    registry = InternalAgentRegistry()
    registry.register("sinden.primary")
    registry.revoke("sinden.primary")

    with pytest.raises(ValueError, match="already registered"):
        registry.register("sinden.primary")


@pytest.mark.parametrize("agent_id", ["", " ", "\t", "\n"])
def test_empty_agent_id_is_rejected(agent_id):
    registry = InternalAgentRegistry()

    with pytest.raises(ValueError, match="non-empty"):
        registry.register(agent_id)


def test_non_string_agent_id_is_rejected():
    registry = InternalAgentRegistry()

    with pytest.raises(TypeError, match="must be a string"):
        registry.register(123)


def test_unknown_agent_is_not_registered_or_active():
    registry = InternalAgentRegistry()

    assert not registry.is_registered("sinden.unknown")
    assert not registry.is_active("sinden.unknown")
    assert registry.get("sinden.unknown") is None


def test_list_agents_returns_immutable_snapshot():
    registry = InternalAgentRegistry()
    registry.register("sinden.primary")
    registry.register("sinden.research")

    records = registry.list_agents()

    assert records == (
        AgentRecord("sinden.primary", True),
        AgentRecord("sinden.research", True),
    )
    assert isinstance(records, tuple)


def test_multiple_internal_agents_can_be_registered():
    registry = InternalAgentRegistry()

    registry.register("sinden.primary")
    registry.register("sinden.research")
    registry.register("sinden.planner")

    assert registry.is_active("sinden.primary")
    assert registry.is_active("sinden.research")
    assert registry.is_active("sinden.planner")
