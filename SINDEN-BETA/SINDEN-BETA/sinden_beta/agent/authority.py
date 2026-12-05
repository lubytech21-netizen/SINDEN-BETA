from dataclasses import dataclass
from datetime import datetime, timezone
from threading import RLock
from uuid import uuid4


@dataclass(frozen=True)
class PermissionGrant:
    grant_id: str
    owner_id: str
    capability: str
    scope: str
    expires_at: datetime
    created_at: datetime


class OwnerAuthority:
    """Owner-controlled, time-limited capability authorization."""

    def __init__(self, owner_id: str):
        if not owner_id or not owner_id.strip():
            raise ValueError("Owner ID is required.")

        self.owner_id = owner_id
        self._grants: dict[str, PermissionGrant] = {}
        self._audit: list[dict] = []
        self._lock = RLock()

    def grant(
        self,
        requester_id: str,
        capability: str,
        scope: str,
        expires_at: datetime,
    ) -> PermissionGrant:
        if requester_id != self.owner_id:
            raise PermissionError("Only the owner can grant permissions.")

        if not capability or not scope:
            raise ValueError("Capability and scope are required.")

        if expires_at.tzinfo is None:
            raise ValueError("Expiry must be timezone-aware.")

        now = datetime.now(timezone.utc)
        if expires_at <= now:
            raise ValueError("Expiry must be in the future.")

        grant = PermissionGrant(
            grant_id=str(uuid4()),
            owner_id=self.owner_id,
            capability=capability,
            scope=scope,
            expires_at=expires_at,
            created_at=now,
        )

        with self._lock:
            self._grants[grant.grant_id] = grant
            self._record("grant", capability, scope, grant.grant_id)

        return grant

    def authorize(
        self,
        capability: str,
        scope: str,
    ) -> bool:
        now = datetime.now(timezone.utc)

        with self._lock:
            for grant in self._grants.values():
                if (
                    grant.capability == capability
                    and grant.scope == scope
                    and grant.expires_at > now
                ):
                    self._record(
                        "authorize",
                        capability,
                        scope,
                        grant.grant_id,
                    )
                    return True

            self._record("deny", capability, scope, None)
            return False

    def revoke(self, requester_id: str, grant_id: str) -> bool:
        if requester_id != self.owner_id:
            raise PermissionError("Only the owner can revoke permissions.")

        with self._lock:
            grant = self._grants.pop(grant_id, None)
            if grant is None:
                return False

            self._record(
                "revoke",
                grant.capability,
                grant.scope,
                grant_id,
            )
            return True

    def audit_log(self) -> list[dict]:
        with self._lock:
            return [dict(entry) for entry in self._audit]

    def _record(
        self,
        action: str,
        capability: str,
        scope: str,
        grant_id: str | None,
    ) -> None:
        self._audit.append({
            "event_id": str(uuid4()),
            "owner_id": self.owner_id,
            "action": action,
            "capability": capability,
            "scope": scope,
            "grant_id": grant_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
