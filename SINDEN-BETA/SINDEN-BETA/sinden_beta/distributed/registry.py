"""MongoDB-backed distributed node registry and task queue."""

import hashlib
import json
import math
import secrets
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from threading import RLock
from uuid import uuid4

from pymongo import ASCENDING, ReturnDocument
from pymongo.errors import DuplicateKeyError

from .. import store


SUPPORTED_TASK_TYPES = {"health_check", "model_metadata"}

DEFAULT_TASK_LEASE_SECONDS = 60
DEFAULT_MAX_TASK_ATTEMPTS = 3
MAX_TASK_ATTEMPTS = 10
MAX_TASK_PAYLOAD_BYTES = 256 * 1024
MAX_TASK_RESULT_BYTES = 256 * 1024
MAX_NODE_CAPABILITIES = 2
MAX_NODE_METRICS_BYTES = 16 * 1024
DEFAULT_NODE_HEARTBEAT_TIMEOUT_SECONDS = 120

_index_lock = RLock()
_indexed_database = None


def _session_kwargs(session):
    """Pass a MongoDB session only when the explicit test adapter omits it."""
    return {"session": session} if session is not None else {}


def _run_registry_transaction(callback):
    """Run a registry operation in a real MongoDB transaction.

    Production deliberately has no non-transactional fallback.
    """
    database = store._database()
    with database.client.start_session() as session:
        return session.with_transaction(callback)


def _fence_active_node(nodes, node_id: str, session, require_online=False) -> bool:
    """Write the node document to serialize worker actions against revocation."""
    query = {
        "node_id": node_id,
        "status": "online" if require_online else {"$ne": "revoked"},
        "token_hash": {"$exists": True, "$nin": [None, ""]},
    }
    result = nodes.update_one(
        query,
        {"$inc": {"security_fence": 1}},
        **_session_kwargs(session),
    )
    return result.matched_count == 1


def _is_node_credential_active(nodes, node_id: str) -> bool:
    """Return whether a node has an active, non-revoked credential."""
    if not isinstance(node_id, str) or not node_id:
        return False

    return nodes.find_one(
        {
            "node_id": node_id,
            "status": {"$ne": "revoked"},
            "token_hash": {"$exists": True, "$nin": [None, ""]},
        },
        {"_id": 1},
    ) is not None


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def _validate_json_value(value):
    """Reject Python-only values and values unsafe for BSON storage."""
    if value is None or isinstance(value, (str, bool)):
        return

    if isinstance(value, int):
        if not -(2**63) <= value <= (2**63 - 1):
            raise ValueError("Integer is outside the supported BSON range.")
        return

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite numbers are not valid JSON.")
        return

    if isinstance(value, list):
        for item in value:
            _validate_json_value(item)
        return

    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings.")
            _validate_json_value(item)
        return

    raise ValueError("Value contains a non-JSON Python type.")


def _validate_json_object(value, field_name: str, max_bytes: int):
    """Validate a JSON object and enforce its encoded UTF-8 size limit."""
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a dictionary.")

    try:
        _validate_json_value(value)
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
        UnicodeEncodeError,
    ) as exc:
        raise ValueError(
            f"{field_name} must contain valid JSON-compatible values."
        ) from exc

    if len(encoded) > max_bytes:
        raise ValueError(
            f"{field_name} exceeds the {max_bytes}-byte limit."
        )


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _public_document(document: dict | None):
    if document is None:
        return None

    result = deepcopy(document)
    result.pop("_id", None)
    result.pop("token_hash", None)
    return result


def _collections():
    """Get persistent collections and ensure their indexes exist."""
    global _indexed_database

    db = store._database()

    with _index_lock:
        if db is not _indexed_database:
            db.distributed_nodes.create_index(
                [("node_id", ASCENDING)],
                unique=True,
            )
            db.distributed_tasks.create_index(
                [
                    ("status", ASCENDING),
                    ("task_type", ASCENDING),
                    ("created_at", ASCENDING),
                ]
            )
            db.distributed_tasks.create_index(
                [("task_id", ASCENDING)],
                unique=True,
            )
            db.distributed_tasks.create_index(
                [
                    ("status", ASCENDING),
                    ("lease_expires_at", ASCENDING),
                ],
                name="task_expiry_recovery",
            )
            _indexed_database = db

    return db.distributed_nodes, db.distributed_tasks


def provision_node(
    node_id: str,
    base_url: str = "",
    capabilities: list[str] | None = None,
):
    """Provision a node and return its raw credential exactly once."""
    if not isinstance(node_id, str) or not node_id.strip():
        raise ValueError("node_id must be a non-empty string.")
    node_id = node_id.strip()
    if len(node_id) > 128:
        raise ValueError("node_id must not exceed 128 characters.")

    if not isinstance(base_url, str) or len(base_url) > 500:
        raise ValueError("base_url must be a string of at most 500 characters.")
    if base_url and not base_url.strip():
        raise ValueError("base_url must not contain only whitespace.")

    if capabilities is None:
        capabilities = []
    if not isinstance(capabilities, list):
        raise ValueError("capabilities must be a list.")
    if len(capabilities) > MAX_NODE_CAPABILITIES:
        raise ValueError(
            f"At most {MAX_NODE_CAPABILITIES} capabilities are allowed."
        )
    if any(
        not isinstance(item, str) or item not in SUPPORTED_TASK_TYPES
        for item in capabilities
    ):
        raise ValueError("capabilities contain an unsupported task type.")
    if len(set(capabilities)) != len(capabilities):
        raise ValueError("capabilities must not contain duplicates.")

    token = secrets.token_urlsafe(32)
    now = utcnow()

    node = {
        "node_id": node_id,
        "base_url": base_url.rstrip("/"),
        "capabilities": list(capabilities or []),
        "status": "online",
        "last_seen": now,
        "created_at": now,
        "token_hash": _hash_token(token),
    }

    nodes, _ = _collections()
    try:
        nodes.insert_one(node)
    except DuplicateKeyError as exc:
        raise ValueError(
            "Node is already registered; provisioning again is not allowed."
        ) from exc

    return {
        "node": _public_document(node),
        "token": token,
    }


def verify_node_token(node_id: str, token: str | None) -> bool:
    """Verify an active node credential without exposing its stored hash."""
    if (
        not isinstance(node_id, str)
        or not node_id
        or not isinstance(token, str)
        or not token
    ):
        return False

    nodes, _ = _collections()
    node = nodes.find_one(
        {"node_id": node_id},
        {"token_hash": 1, "status": 1},
    )

    if not node or node.get("status") == "revoked":
        return False

    stored_hash = node.get("token_hash")
    if not isinstance(stored_hash, str) or not stored_hash:
        return False

    return secrets.compare_digest(_hash_token(token), stored_hash)

def revoke_node_token(node_id: str) -> bool:
    """Revoke a node credential and preserve an explicit audit state."""
    if not isinstance(node_id, str) or not node_id:
        return False

    nodes, _ = _collections()
    result = nodes.update_one(
        {
            "node_id": node_id,
            "status": {"$ne": "revoked"},
            "token_hash": {"$exists": True, "$nin": [None, ""]},
        },
        {
            "$set": {
                "status": "revoked",
                "revoked_at": utcnow(),
            },
            "$unset": {"token_hash": ""},
        },
    )
    return result.modified_count == 1

def heartbeat(node_id: str, metrics: dict | None = None):
    if metrics is None:
        metrics = {}

    _validate_json_object(
        metrics,
        "metrics",
        MAX_NODE_METRICS_BYTES,
    )

    nodes, _ = _collections()

    result = nodes.update_one(
        {
            "node_id": node_id,
            "status": {"$ne": "revoked"},
            "token_hash": {"$exists": True, "$nin": [None, ""]},
        },
        {
            "$set": {
                "status": "online",
                "last_seen": utcnow(),
                "metrics": deepcopy(metrics),
            }
        },
    )

    if result.matched_count == 0:
        return None

    return _public_document(nodes.find_one({"node_id": node_id}))


def mark_stale_nodes(
    timeout_seconds: int = DEFAULT_NODE_HEARTBEAT_TIMEOUT_SECONDS,
    now: str | None = None,
):
    """Mark online nodes offline when their heartbeat becomes stale."""
    if (
        not isinstance(timeout_seconds, int)
        or isinstance(timeout_seconds, bool)
        or timeout_seconds < 1
    ):
        raise ValueError("timeout_seconds must be a positive integer.")

    nodes, _ = _collections()

    current_time = (
        datetime.fromisoformat(now)
        if now is not None
        else datetime.now(timezone.utc)
    )

    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)

    cutoff = (
        current_time.astimezone(timezone.utc)
        - timedelta(seconds=timeout_seconds)
    ).isoformat()

    result = nodes.update_many(
        {
            "status": "online",
            "$or": [
                {"last_seen": {"$lte": cutoff}},
                {"last_seen": {"$exists": False}},
            ],
        },
        {"$set": {"status": "offline"}},
    )

    return result.modified_count


def list_nodes():
    mark_stale_nodes()

    nodes, _ = _collections()
    return [
        _public_document(node)
        for node in nodes.find().sort("node_id", ASCENDING)
    ]


def enqueue_task(
    task_type: str,
    payload: dict,
    max_attempts: int = DEFAULT_MAX_TASK_ATTEMPTS,
):
    if not isinstance(task_type, str) or task_type not in SUPPORTED_TASK_TYPES:
        raise ValueError("Unsupported task type.")

    _validate_json_object(
        payload,
        "payload",
        MAX_TASK_PAYLOAD_BYTES,
    )

    if (
        not isinstance(max_attempts, int)
        or isinstance(max_attempts, bool)
        or not 1 <= max_attempts <= MAX_TASK_ATTEMPTS
    ):
        raise ValueError(
            f"max_attempts must be an integer between 1 and {MAX_TASK_ATTEMPTS}."
        )

    task = {
        "task_id": str(uuid4()),
        "task_type": task_type,
        "payload": deepcopy(payload),
        "status": "queued",
        "created_at": utcnow(),
        "attempts": 0,
        "max_attempts": max_attempts,
        "result": None,
    }

    _, tasks = _collections()
    tasks.insert_one(task)

    return _public_document(task)


def recover_expired_tasks(now: str | None = None):
    """Requeue expired tasks or fail them after their retry limit."""
    _, tasks = _collections()
    current_time = (
        datetime.fromisoformat(now)
        if now is not None
        else datetime.now(timezone.utc)
    )
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)
    now = current_time.astimezone(timezone.utc).isoformat()

    expired_filter = {
        "status": "running",
        "$or": [
            {"lease_expires_at": {"$lte": now}},
            {"lease_expires_at": {"$exists": False}},
        ],
    }

    recovered = 0
    failed = 0

    for task in tasks.find(expired_filter):
        attempts = task.get("attempts", 0)
        max_attempts = task.get(
            "max_attempts",
            DEFAULT_MAX_TASK_ATTEMPTS,
        )

        ownership_filter = {
            "task_id": task["task_id"],
            "status": "running",
        }

        if "lease_expires_at" in task:
            ownership_filter["lease_expires_at"] = task["lease_expires_at"]
        else:
            ownership_filter["lease_expires_at"] = {"$exists": False}

        if "lease_id" in task:
            ownership_filter["lease_id"] = task["lease_id"]
        else:
            ownership_filter["lease_id"] = {"$exists": False}

        if attempts < max_attempts:
            update = tasks.update_one(
                ownership_filter,
                {
                    "$set": {"status": "queued"},
                    "$unset": {
                        "node_id": "",
                        "started_at": "",
                        "lease_expires_at": "",
                        "lease_id": "",
                    },
                },
            )
            recovered += update.modified_count
        else:
            update = tasks.update_one(
                ownership_filter,
                {
                    "$set": {
                        "status": "failed",
                        "failed_at": now,
                        "error": "Task lease expired; retry limit reached.",
                    },
                    "$unset": {
                        "node_id": "",
                        "started_at": "",
                        "lease_expires_at": "",
                        "lease_id": "",
                    },
                },
            )
            failed += update.modified_count

    return {"recovered": recovered, "failed": failed}


def claim_task(
    node_id: str,
    lease_seconds: int = DEFAULT_TASK_LEASE_SECONDS,
):
    """Atomically claim a supported task and establish a unique lease."""
    if (
        not isinstance(lease_seconds, int)
        or isinstance(lease_seconds, bool)
        or lease_seconds < 1
    ):
        raise ValueError("lease_seconds must be a positive integer.")

    nodes, tasks = _collections()
    now = utcnow()

    recover_expired_tasks(now)
    mark_stale_nodes(now=now)

    lease_expires_at = (
        datetime.now(timezone.utc) + timedelta(seconds=lease_seconds)
    ).isoformat()
    lease_id = str(uuid4())

    def operation(session):
        options = _session_kwargs(session)
        node = nodes.find_one(
            {
                "node_id": node_id,
                "status": "online",
                "token_hash": {"$exists": True, "$nin": [None, ""]},
            },
            {"capabilities": 1},
            **options,
        )

        if not node:
            return None

        capabilities = node.get("capabilities", [])
        if not capabilities:
            return None

        # This write conflicts with revoke_node_token's update of this node.
        if not _fence_active_node(
            nodes, node_id, session, require_online=True
        ):
            return None

        task = tasks.find_one_and_update(
            {
                "status": "queued",
                "task_type": {"$in": capabilities},
            },
            {
                "$set": {
                    "status": "running",
                    "node_id": node_id,
                    "started_at": now,
                    "lease_expires_at": lease_expires_at,
                    "lease_id": lease_id,
                },
                "$inc": {"attempts": 1},
            },
            sort=[
                ("created_at", ASCENDING),
                ("_id", ASCENDING),
            ],
            return_document=ReturnDocument.AFTER,
            **options,
        )
        return _public_document(task)

    return _run_registry_transaction(operation)


def renew_task_lease(
    task_id: str,
    node_id: str,
    lease_id: str,
    lease_seconds: int = DEFAULT_TASK_LEASE_SECONDS,
):
    """Extend a lease only when its exact generation is still valid."""
    if not isinstance(lease_id, str) or not lease_id.strip():
        raise ValueError("lease_id must be a non-empty string.")

    if (
        not isinstance(lease_seconds, int)
        or isinstance(lease_seconds, bool)
        or lease_seconds < 1
    ):
        raise ValueError("lease_seconds must be a positive integer.")

    nodes, tasks = _collections()
    now = utcnow()
    new_expiry = (
        datetime.now(timezone.utc) + timedelta(seconds=lease_seconds)
    ).isoformat()

    def operation(session):
        options = _session_kwargs(session)

        if not _fence_active_node(nodes, node_id, session):
            return None

        task = tasks.find_one_and_update(
            {
                "task_id": task_id,
                "node_id": node_id,
                "lease_id": lease_id,
                "status": "running",
                "lease_expires_at": {"$gt": now},
            },
            {"$set": {"lease_expires_at": new_expiry}},
            return_document=ReturnDocument.AFTER,
            **options,
        )
        return _public_document(task)

    return _run_registry_transaction(operation)


def finish_task(
    task_id: str,
    node_id: str,
    lease_id: str,
    result: dict,
):
    """Complete a task only when its exact lease generation is active."""
    _validate_json_object(
        result,
        "result",
        MAX_TASK_RESULT_BYTES,
    )

    if not isinstance(lease_id, str) or not lease_id.strip():
        raise ValueError("lease_id must be a non-empty string.")

    nodes, tasks = _collections()
    now = utcnow()

    def operation(session):
        options = _session_kwargs(session)

        if not _fence_active_node(nodes, node_id, session):
            return None

        task = tasks.find_one_and_update(
            {
                "task_id": task_id,
                "node_id": node_id,
                "lease_id": lease_id,
                "status": "running",
                "lease_expires_at": {"$gt": now},
            },
            {
                "$set": {
                    "status": "completed",
                    "result": deepcopy(result),
                    "completed_at": now,
                }
            },
            return_document=ReturnDocument.AFTER,
            **options,
        )
        return _public_document(task)

    return _run_registry_transaction(operation)


def get_task(task_id: str):
    _, tasks = _collections()
    return _public_document(tasks.find_one({"task_id": task_id}))
