from dataclasses import dataclass
from datetime import datetime, timezone
from threading import RLock
from uuid import uuid4

from .audit import AuditLogger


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

    def __init__(self, owner_id: str, audit: AuditLogger | None = None):
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("Owner ID is required.")

        self._owner_id = owner_id.strip()
        self.audit = audit or AuditLogger()
        self._grants: dict[str, PermissionGrant] = {}
        self._lock = RLock()

    def __setattr__(self, name, value):
        if name == "_owner_id" and hasattr(self, "_owner_id"):
            raise AttributeError("Owner ID is immutable.")
        object.__setattr__(self, name, value)

    @property
    def owner_id(self) -> str:
        return self._owner_id

    def grant(self, requester_id, capability, scope, expires_at):
        if requester_id != self.owner_id:
            raise PermissionError("Only the owner can grant permissions.")
        if not isinstance(capability, str) or not capability.strip():
            raise ValueError("Capability is required.")
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("Scope is required.")
        if not isinstance(expires_at, datetime) or expires_at.tzinfo is None:
            raise ValueError("Expiry must be timezone-aware.")

        try:
            if expires_at.utcoffset() is None:
                raise ValueError("Expiry must have a valid UTC offset.")
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Expiry must have a valid UTC offset.") from exc

        now = datetime.now(timezone.utc)
        expiry = expires_at.astimezone(timezone.utc)
        if expiry <= now:
            raise ValueError("Expiry must be in the future.")

        grant = PermissionGrant(
            str(uuid4()), self.owner_id, capability.strip(),
            scope.strip(), expiry, now,
        )
        with self._lock:
            self._grants[grant.grant_id] = grant
            try:
                self.audit.record(
                    "permission_granted",
                    owner_id=self.owner_id,
                    capability=grant.capability,
                    scope=grant.scope,
                    grant_id=grant.grant_id,
                )
            except Exception:
                self._grants.pop(grant.grant_id, None)
                raise

        return grant

    def authorize(self, capability: str, scope: str) -> bool:
        now = datetime.now(timezone.utc)
        with self._lock:
            allowed = any(
                item.capability == capability
                and item.scope == scope
                and item.expires_at > now
                for item in self._grants.values()
            )

        self.audit.record(
            "permission_authorized" if allowed else "permission_denied",
            capability=capability,
            scope=scope,
        )
        return allowed

    def revoke(self, requester_id: str, grant_id: str) -> bool:
        if requester_id != self.owner_id:
            raise PermissionError("Only the owner can revoke permissions.")

        with self._lock:
            grant = self._grants.pop(grant_id, None)

        if grant is None:
            return False

        self.audit.record(
            "permission_revoked",
            owner_id=self.owner_id,
            grant_id=grant_id,
            capability=grant.capability,
            scope=grant.scope,
        )
        return True

    def list_grants(self):
        with self._lock:
            return list(self._grants.values())
