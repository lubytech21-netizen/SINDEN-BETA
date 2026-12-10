from datetime import datetime, timedelta, timezone
from uuid import uuid4

import mongomock
import pytest

from sinden_beta import store
from sinden_beta.distributed import registry


@pytest.fixture
def isolated_database(monkeypatch):
    mongo_client = mongomock.MongoClient()
    database = mongo_client["sinden_nodes_test"]

    monkeypatch.setattr(store, "_database", lambda: database)
    monkeypatch.setattr(
        registry,
        "_run_registry_transaction",
        lambda callback: callback(None),
    )

    yield database

    mongo_client.close()


def test_stale_node_becomes_offline(isolated_database):
    node_id = f"stale-{uuid4().hex}"
    registry.provision_node(node_id, capabilities=["health_check"])

    old_time = (
        datetime.now(timezone.utc) - timedelta(seconds=180)
    ).isoformat()

    isolated_database.distributed_nodes.update_one(
        {"node_id": node_id},
        {"$set": {"last_seen": old_time}},
    )

    changed = registry.mark_stale_nodes()

    node = isolated_database.distributed_nodes.find_one(
        {"node_id": node_id}
    )

    assert changed == 1
    assert node["status"] == "offline"


def test_recent_heartbeat_keeps_node_online(isolated_database):
    node_id = f"fresh-{uuid4().hex}"
    registry.provision_node(node_id, capabilities=["health_check"])

    changed = registry.mark_stale_nodes()

    node = isolated_database.distributed_nodes.find_one(
        {"node_id": node_id}
    )

    assert changed == 0
    assert node["status"] == "online"


def test_heartbeat_restores_offline_node(isolated_database):
    node_id = f"restore-{uuid4().hex}"
    registry.provision_node(node_id, capabilities=["health_check"])

    isolated_database.distributed_nodes.update_one(
        {"node_id": node_id},
        {"$set": {"status": "offline"}},
    )

    restored = registry.heartbeat(node_id, {"reconnected": True})

    assert restored["status"] == "online"
    assert restored["metrics"]["reconnected"] is True


def test_offline_node_cannot_claim_task(isolated_database):
    node_id = f"offline-{uuid4().hex}"
    registry.provision_node(node_id, capabilities=["health_check"])

    task = registry.enqueue_task("health_check", {})

    old_time = (
        datetime.now(timezone.utc) - timedelta(seconds=180)
    ).isoformat()

    isolated_database.distributed_nodes.update_one(
        {"node_id": node_id},
        {"$set": {"last_seen": old_time}},
    )

    claimed = registry.claim_task(node_id)

    assert claimed is None
    assert registry.get_task(task["task_id"])["status"] == "queued"

    node = isolated_database.distributed_nodes.find_one(
        {"node_id": node_id}
    )
    assert node["status"] == "offline"


def test_list_nodes_updates_stale_status(isolated_database):
    node_id = f"list-{uuid4().hex}"
    registry.provision_node(node_id)

    old_time = (
        datetime.now(timezone.utc) - timedelta(seconds=180)
    ).isoformat()

    isolated_database.distributed_nodes.update_one(
        {"node_id": node_id},
        {"$set": {"last_seen": old_time}},
    )

    listed = registry.list_nodes()
    node = next(item for item in listed if item["node_id"] == node_id)

    assert node["status"] == "offline"


def test_invalid_node_timeout_is_rejected(isolated_database):
    with pytest.raises(ValueError):
        registry.mark_stale_nodes(timeout_seconds=0)

    with pytest.raises(ValueError):
        registry.mark_stale_nodes(timeout_seconds=True)

@pytest.mark.parametrize(
    "metrics",
    [
        {"value": float("nan")},
        {"value": object()},
        {"blob": "x" * (registry.MAX_NODE_METRICS_BYTES + 1)},
    ],
    ids=["nan", "non-json-object", "oversized"],
)
def test_invalid_heartbeat_metrics_do_not_mutate_node(
    isolated_database,
    metrics,
):
    node_id = f"invalid-heartbeat-{uuid4().hex}"
    registry.provision_node(node_id, capabilities=["health_check"])

    original_last_seen = "2020-01-01T00:00:00+00:00"
    original_metrics = {"previous": "preserved"}

    isolated_database.distributed_nodes.update_one(
        {"node_id": node_id},
        {
            "$set": {
                "status": "offline",
                "last_seen": original_last_seen,
                "metrics": original_metrics,
            }
        },
    )

    before = isolated_database.distributed_nodes.find_one(
        {"node_id": node_id}
    )

    with pytest.raises(ValueError):
        registry.heartbeat(node_id, metrics)

    after = isolated_database.distributed_nodes.find_one(
        {"node_id": node_id}
    )

    for field in ("status", "last_seen", "metrics"):
        assert after[field] == before[field]


def test_heartbeat_metrics_at_size_limit_are_accepted(isolated_database):
    node_id = f"limit-heartbeat-{uuid4().hex}"
    registry.provision_node(node_id, capabilities=["health_check"])

    # JSON encoding adds {"blob":""} around the string.
    overhead = len('{"blob":""}'.encode("utf-8"))
    metrics = {
        "blob": "x" * (registry.MAX_NODE_METRICS_BYTES - overhead)
    }

    restored = registry.heartbeat(node_id, metrics)

    assert restored["status"] == "online"
    assert restored["metrics"] == metrics

