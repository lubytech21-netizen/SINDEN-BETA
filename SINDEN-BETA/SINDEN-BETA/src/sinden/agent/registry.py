"""Trusted registry for SINDEN-controlled internal agents."""

from dataclasses import dataclass
from threading import RLock


@dataclass(frozen=True)
class AgentRecord:
    agent_id: str
    active: bool


class InternalAgentRegistry:
    """Manage identities of agents controlled by the trusted SINDEN runtime."""

    def __init__(self) -> None:
        self._agents: dict[str, AgentRecord] = {}
        self._lock = RLock()

    @staticmethod
    def _validate_agent_id(agent_id: str) -> str:
        if not isinstance(agent_id, str):
            raise TypeError("agent_id must be a string.")
        if not agent_id.strip():
            raise ValueError("agent_id must be a non-empty string.")
        return agent_id.strip()

    def register(self, agent_id: str) -> AgentRecord:
        """Register a new internal agent. Existing IDs cannot be reused."""
        normalized = self._validate_agent_id(agent_id)

        with self._lock:
            if normalized in self._agents:
                raise ValueError(
                    f"Agent is already registered: {normalized}"
                )

            record = AgentRecord(agent_id=normalized, active=True)
            self._agents[normalized] = record
            return record

    def revoke(self, agent_id: str) -> AgentRecord:
        """Permanently deactivate a registered agent identity."""
        normalized = self._validate_agent_id(agent_id)

        with self._lock:
            current = self._agents.get(normalized)
            if current is None:
                raise KeyError(f"Unknown agent: {normalized}")

            if not current.active:
                return current

            record = AgentRecord(agent_id=normalized, active=False)
            self._agents[normalized] = record
            return record

    def get(self, agent_id: str) -> AgentRecord | None:
        """Return an immutable record, or None when the ID is unknown."""
        normalized = self._validate_agent_id(agent_id)

        with self._lock:
            return self._agents.get(normalized)

    def is_registered(self, agent_id: str) -> bool:
        """Return whether an ID has ever been registered."""
        return self.get(agent_id) is not None

    def is_active(self, agent_id: str) -> bool:
        """Return whether a registered agent is currently active."""
        record = self.get(agent_id)
        return record is not None and record.active

    def list_agents(self) -> tuple[AgentRecord, ...]:
        """Return a stable snapshot of all registered agent records."""
        with self._lock:
            return tuple(self._agents.values())
