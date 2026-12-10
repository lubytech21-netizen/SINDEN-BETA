from dataclasses import dataclass
from datetime import datetime, timezone
from threading import RLock
from uuid import uuid4
import hashlib
import json
import math


def _validate_json_value(value):
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("JSON object keys must be strings.")
        for item in value.values():
            _validate_json_value(item)

    elif isinstance(value, list):
        for item in value:
            _validate_json_value(item)

    elif value is None or isinstance(value, (str, bool, int)):
        return

    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite numbers are not valid JSON.")

    else:
        raise ValueError("Unsupported JSON value.")


def payload_digest(payload: dict) -> str:
    if not isinstance(payload, dict):
        raise TypeError("Payload must be a dictionary.")
    try:
        _validate_json_value(payload)
        raw = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Payload must be JSON serializable.") from exc
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ApprovalToken:
    token_id: str
    approver_id: str
    tool_name: str
    capability: str
    scope: str
    workspace: str | None
    payload_digest: str
    expires_at: datetime
    created_at: datetime


class ApprovalManager:
    """Action-bound, expiring, single-use owner approvals."""

    def __init__(self, owner_id: str):
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("Owner ID is required.")
        self._owner_id = owner_id.strip()
        self._tokens = {}
        self._consumed = set()
        self._lock = RLock()

    def __setattr__(self, name, value):
        if name == "_owner_id" and hasattr(self, "_owner_id"):
            raise AttributeError("Owner ID is immutable.")
        object.__setattr__(self, name, value)

    @property
    def owner_id(self) -> str:
        return self._owner_id

    def issue(
        self, requester_id: str, *, tool_name: str,
        capability: str, scope: str, payload: dict,
        expires_at: datetime, workspace: str | None = None,
    ):
        if requester_id != self.owner_id:
            raise PermissionError("Only the owner can approve an action.")
        if not all(
            isinstance(v, str) and v.strip()
            for v in (tool_name, capability, scope)
        ):
            raise ValueError("Tool, capability, and scope are required.")
        if workspace is not None and (
            not isinstance(workspace, str)
            or not workspace.strip()
        ):
            raise ValueError("Workspace must be a non-empty string or None.")

        if workspace is not None and (
            not isinstance(workspace, str)
            or not workspace.strip()
        ):
            raise ValueError("Workspace must be a non-empty string or None.")

        if (
            not isinstance(expires_at, datetime)
            or expires_at.tzinfo is None
        ):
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

        token = ApprovalToken(
            token_id=str(uuid4()),
            approver_id=self.owner_id,
            tool_name=tool_name,
            capability=capability,
            scope=scope,
            workspace=workspace,
            payload_digest=payload_digest(payload),
            expires_at=expiry,
            created_at=now,
        )
        with self._lock:
            self._tokens[token.token_id] = token
        return token

    def consume(
        self, token_id: str, *, tool_name: str,
        capability: str, scope: str, payload: dict,
        workspace: str | None = None,
    ) -> bool:
        if workspace is not None and (
            not isinstance(workspace, str)
            or not workspace.strip()
        ):
            raise ValueError("Workspace must be a non-empty string or None.")

        digest = payload_digest(payload)
        now = datetime.now(timezone.utc)

        with self._lock:
            token = self._tokens.get(token_id)
            if token is None:
                raise PermissionError("Approval token is unknown.")
            if token_id in self._consumed:
                raise PermissionError("Approval token was already used.")
            if token.expires_at <= now:
                raise PermissionError("Approval token has expired.")

            if (
                token.approver_id != self.owner_id
                or token.tool_name != tool_name
                or token.capability != capability
                or token.scope != scope
                or token.workspace != workspace
                or token.payload_digest != digest
            ):
                raise PermissionError("Approval does not match this action.")

            self._consumed.add(token_id)
            return True
