from uuid import uuid4

import mongomock
import pytest

from sinden_beta import store
from sinden_beta.distributed import registry


@pytest.fixture
def isolated_database(monkeypatch):
    mongo_client = mongomock.MongoClient()
    database = mongo_client["sinden_lease_test"]
    monkeypatch.setattr(store, "_database", lambda: database)
    monkeypatch.setattr(
        registry,
        "_run_registry_transaction",
        lambda callback: callback(None),
    )
    yield database
    mongo_client.close()


def create_node(node_id, capabilities=None):
    return registry.provision_node(
        node_id,
        capabilities=capabilities or ["health_check"],
    )


def create_claimed_task(database, max_attempts=3):
    suffix = uuid4().hex
    node_id = f"node-{suffix}"

    create_node(node_id)

    task = registry.enqueue_task(
        "health_check",
        {"test": True},
        max_attempts=max_attempts,
    )

    claimed = registry.claim_task(node_id)

    assert claimed is not None
    assert claimed["task_id"] == task["task_id"]

    return node_id, claimed


def expire_task(database, task_id):
    database.distributed_tasks.update_one(
        {"task_id": task_id},
        {"$set": {"lease_expires_at": "2000-01-01T00:00:00+00:00"}},
    )


def test_expired_task_is_requeued_and_claimed_again(isolated_database):
    node_a, task = create_claimed_task(isolated_database)
    node_b = f"replacement-{uuid4().hex}"
    create_node(node_b)

    expire_task(isolated_database, task["task_id"])

    recovery = registry.recover_expired_tasks()

    assert recovery == {"recovered": 1, "failed": 0}

    reclaimed = registry.claim_task(node_b)

    assert reclaimed is not None
    assert reclaimed["task_id"] == task["task_id"]
    assert reclaimed["node_id"] == node_b
    assert reclaimed["attempts"] == 2
    assert reclaimed["status"] == "running"
    assert reclaimed["lease_id"] != task["lease_id"]


def test_task_fails_after_maximum_attempts(isolated_database):
    node_id, task = create_claimed_task(
        isolated_database,
        max_attempts=1,
    )

    expire_task(isolated_database, task["task_id"])

    recovery = registry.recover_expired_tasks()
    stored = registry.get_task(task["task_id"])

    assert recovery == {"recovered": 0, "failed": 1}
    assert stored["status"] == "failed"
    assert stored["attempts"] == 1
    assert stored["error"] == (
        "Task lease expired; retry limit reached."
    )
    assert "node_id" not in stored


def test_only_owner_can_renew_unexpired_lease(isolated_database):
    node_id, task = create_claimed_task(isolated_database)
    old_expiry = task["lease_expires_at"]

    rejected = registry.renew_task_lease(
        task["task_id"],
        "another-node",
        task["lease_id"],
    )

    assert rejected is None

    renewed = registry.renew_task_lease(
        task["task_id"],
        node_id,
        task["lease_id"],
    )

    assert renewed is not None
    assert renewed["lease_expires_at"] > old_expiry
    assert renewed["node_id"] == node_id


def test_expired_worker_cannot_finish_task(isolated_database):
    node_id, task = create_claimed_task(isolated_database)

    expire_task(isolated_database, task["task_id"])

    result = registry.finish_task(
        task["task_id"],
        node_id,
        task["lease_id"],
        {"ok": True},
    )

    assert result is None

    recovery = registry.recover_expired_tasks()
    stored = registry.get_task(task["task_id"])

    assert recovery == {"recovered": 1, "failed": 0}
    assert stored["status"] == "queued"
    assert stored["result"] is None


def test_invalid_attempt_and_lease_limits_are_rejected(isolated_database):
    with pytest.raises(ValueError):
        registry.enqueue_task(
            "health_check",
            {},
            max_attempts=0,
        )

    node_id = f"node-{uuid4().hex}"
    create_node(node_id)

    with pytest.raises(ValueError):
        registry.claim_task(node_id, lease_seconds=0)

    registry.enqueue_task("health_check", {})
    task = registry.claim_task(node_id)

    assert task is not None
    assert task["lease_id"]

    with pytest.raises(ValueError):
        registry.renew_task_lease(
            task["task_id"],
            node_id,
            task["lease_id"],
            lease_seconds=0,
        )



def test_old_lease_cannot_finish_reclaimed_task_by_same_node(
    isolated_database,
):
    node_id, first_claim = create_claimed_task(isolated_database)

    expire_task(isolated_database, first_claim["task_id"])
    recovery = registry.recover_expired_tasks()

    assert recovery == {"recovered": 1, "failed": 0}

    second_claim = registry.claim_task(node_id)

    assert second_claim is not None
    assert second_claim["task_id"] == first_claim["task_id"]
    assert second_claim["lease_id"] != first_claim["lease_id"]

    stale_finish = registry.finish_task(
        first_claim["task_id"],
        node_id,
        first_claim["lease_id"],
        {"from": "stale-worker"},
    )

    assert stale_finish is None

    stale_renewal = registry.renew_task_lease(
        second_claim["task_id"],
        node_id,
        first_claim["lease_id"],
    )

    assert stale_renewal is None

    valid_finish = registry.finish_task(
        second_claim["task_id"],
        node_id,
        second_claim["lease_id"],
        {"from": "current-worker"},
    )

    assert valid_finish is not None
    assert valid_finish["status"] == "completed"
    assert valid_finish["result"] == {"from": "current-worker"}


def test_claim_generates_unique_lease_ids(isolated_database):
    node_id, first_claim = create_claimed_task(isolated_database)

    expire_task(isolated_database, first_claim["task_id"])
    registry.recover_expired_tasks()

    second_claim = registry.claim_task(node_id)

    assert second_claim["lease_id"]
    assert second_claim["lease_id"] != first_claim["lease_id"]


def test_recovery_normalizes_now_with_non_utc_offset(isolated_database):
    node_id, task = create_claimed_task(isolated_database)

    # 03:30 UTC is later than 04:00 on the previous UTC day (+07:00).
    isolated_database.distributed_tasks.update_one(
        {"task_id": task["task_id"]},
        {"$set": {"lease_expires_at": "2026-12-06T03:30:00+00:00"}},
    )

    recovery = registry.recover_expired_tasks(
        now="2026-12-06T04:00:00+07:00",
    )

    stored = registry.get_task(task["task_id"])

    assert recovery == {"recovered": 0, "failed": 0}
    assert stored["status"] == "running"


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {"bad": object()},
        {"bad": float("nan")},
        {"bad": float("inf")},
        {1: "non-string key"},
    ],
)
def test_enqueue_rejects_non_json_payloads(isolated_database, payload):
    with pytest.raises(ValueError):
        registry.enqueue_task("health_check", payload)


def test_enqueue_rejects_oversized_payload(isolated_database):
    payload = {"data": "x" * registry.MAX_TASK_PAYLOAD_BYTES}

    with pytest.raises(ValueError, match="payload exceeds"):
        registry.enqueue_task("health_check", payload)


@pytest.mark.parametrize("attempts", [0, -1, 11, True, 1.5])
def test_enqueue_rejects_invalid_attempt_limits(isolated_database, attempts):
    with pytest.raises(ValueError):
        registry.enqueue_task(
            "health_check",
            {},
            max_attempts=attempts,
        )


@pytest.mark.parametrize(
    "capabilities",
    [
        ["unsupported"],
        ["health_check", "model_metadata", "health_check"],
        ["health_check", "model_metadata", "unsupported"],
        ["health_check", "health_check"],
        ["health_check", ["model_metadata"]],
        "health_check",
        [1],
    ],
)
def test_provision_rejects_invalid_capabilities(
    isolated_database,
    capabilities,
):
    with pytest.raises(ValueError):
        registry.provision_node(
            f"invalid-node-{uuid4().hex}",
            capabilities=capabilities,
        )


def test_provision_rejects_invalid_node_id_and_base_url(isolated_database):
    with pytest.raises(ValueError):
        registry.provision_node("   ")

    with pytest.raises(ValueError):
        registry.provision_node("x" * 129)

    with pytest.raises(ValueError):
        registry.provision_node("valid-node", base_url="x" * 501)


def test_finish_rejects_invalid_result_without_completing_task(
    isolated_database,
):
    node_id, task = create_claimed_task(isolated_database)

    with pytest.raises(ValueError):
        registry.finish_task(
            task["task_id"],
            node_id,
            task["lease_id"],
            {"invalid": float("nan")},
        )

    stored = registry.get_task(task["task_id"])
    assert stored["status"] == "running"
    assert stored["result"] is None


def test_finish_rejects_oversized_result(isolated_database):
    node_id, task = create_claimed_task(isolated_database)
    result = {"data": "x" * registry.MAX_TASK_RESULT_BYTES}

    with pytest.raises(ValueError, match="result exceeds"):
        registry.finish_task(
            task["task_id"],
            node_id,
            task["lease_id"],
            result,
        )

    stored = registry.get_task(task["task_id"])
    assert stored["status"] == "running"
    assert stored["result"] is None


def test_json_payload_at_size_limit_is_accepted(isolated_database):
    # Encoded payload is exactly the configured limit.
    payload = {"data": "x" * (registry.MAX_TASK_PAYLOAD_BYTES - 11)}
    task = registry.enqueue_task("health_check", payload)

    assert task["status"] == "queued"
    assert len(task["payload"]["data"]) == registry.MAX_TASK_PAYLOAD_BYTES - 11


def test_revoked_node_cannot_claim_task(isolated_database):
    node_id = f"revoked-{uuid4().hex}"
    create_node(node_id)

    task = registry.enqueue_task("health_check", {"test": True})

    assert registry.revoke_node_token(node_id) is True
    assert registry.claim_task(node_id) is None
    assert registry.get_task(task["task_id"])["status"] == "queued"


def test_revoked_node_cannot_renew_or_finish_task(isolated_database):
    node_id, task = create_claimed_task(isolated_database)

    assert registry.revoke_node_token(node_id) is True

    assert registry.renew_task_lease(
        task["task_id"], node_id, task["lease_id"]
    ) is None

    assert registry.finish_task(
        task["task_id"], node_id, task["lease_id"], {"ok": True}
    ) is None

    assert registry.get_task(task["task_id"])["status"] == "running"


def test_credentialless_online_node_cannot_claim_task(isolated_database):
    node_id = f"credentialless-{uuid4().hex}"
    create_node(node_id)

    isolated_database.distributed_nodes.update_one(
        {"node_id": node_id},
        {"$unset": {"token_hash": ""}},
    )

    task = registry.enqueue_task("health_check", {"test": True})

    assert registry.claim_task(node_id) is None
    assert registry.get_task(task["task_id"])["status"] == "queued"


def test_credentialless_node_cannot_renew_or_finish_task(isolated_database):
    node_id, task = create_claimed_task(isolated_database)

    isolated_database.distributed_nodes.update_one(
        {"node_id": node_id},
        {"$unset": {"token_hash": ""}},
    )

    assert registry.renew_task_lease(
        task["task_id"], node_id, task["lease_id"]
    ) is None

    assert registry.finish_task(
        task["task_id"], node_id, task["lease_id"], {"ok": True}
    ) is None


def test_revoked_node_heartbeat_cannot_restore_online(isolated_database):
    node_id = f"revoked-heartbeat-{uuid4().hex}"
    create_node(node_id)

    assert registry.revoke_node_token(node_id) is True
    assert registry.heartbeat(node_id, {"test": True}) is None

    stored = isolated_database.distributed_nodes.find_one(
        {"node_id": node_id}
    )
    assert stored["status"] == "revoked"
    assert "token_hash" not in stored


def test_duplicate_node_provisioning_is_rejected(isolated_database):
    node_id = f"duplicate-{uuid4().hex}"
    first = create_node(node_id)

    with pytest.raises(ValueError, match="already registered"):
        create_node(node_id)

    assert registry.verify_node_token(node_id, first["token"]) is True
