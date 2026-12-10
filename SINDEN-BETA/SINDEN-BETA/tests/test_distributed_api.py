import mongomock
import pytest
from fastapi.testclient import TestClient

from sinden_beta.api import app
from sinden_beta import store
from sinden_beta.distributed import registry


@pytest.fixture(autouse=True)
def clean_registry(monkeypatch):
    """Give each test an isolated persistent MongoDB mock."""
    mongo_client = mongomock.MongoClient()
    database = mongo_client["sinden_distributed_test"]

    monkeypatch.setattr(store, "_database", lambda: database)
    monkeypatch.setattr(
        registry,
        "_run_registry_transaction",
        lambda callback: callback(None),
    )

    yield

    mongo_client.close()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("SINDEN_API_KEY", "test-admin-secret")
    return TestClient(app)


def admin_headers():
    return {"X-API-Key": "test-admin-secret"}


def provision_node(client, node_id, capabilities=None):
    response = client.post(
        "/v1/nodes/register",
        headers=admin_headers(),
        json={
            "node_id": node_id,
            "base_url": "",
            "capabilities": capabilities or [],
        },
    )
    assert response.status_code == 200
    return response.json()


def node_headers(token):
    return {"X-Node-Token": token}


def test_admin_provisions_node_and_token_is_not_listed(client):
    provisioned = provision_node(
        client,
        "node-a",
        ["health_check"],
    )

    assert provisioned["node"]["node_id"] == "node-a"
    assert provisioned["token"]

    response = client.get(
        "/v1/nodes",
        headers=admin_headers(),
    )

    assert response.status_code == 200

    nodes = response.json()["nodes"]
    assert len(nodes) == 1
    assert nodes[0]["node_id"] == "node-a"
    assert "token" not in nodes[0]
    assert "token_hash" not in nodes[0]


def test_provisioning_requires_admin_api_key(client):
    response = client.post(
        "/v1/nodes/register",
        json={
            "node_id": "unauthorized-node",
            "capabilities": ["health_check"],
        },
    )

    assert response.status_code == 401


def test_node_token_authenticates_heartbeat(client):
    provisioned = provision_node(
        client,
        "node-a",
        ["health_check"],
    )

    response = client.post(
        "/v1/nodes/node-a/heartbeat",
        headers=node_headers(provisioned["token"]),
        json={"metrics": {"test": True}},
    )

    assert response.status_code == 200
    assert response.json()["node"]["node_id"] == "node-a"


def test_invalid_node_token_is_rejected(client):
    provision_node(client, "node-a", ["health_check"])

    response = client.post(
        "/v1/nodes/node-a/heartbeat",
        headers=node_headers("invalid-token"),
        json={"metrics": {}},
    )

    assert response.status_code == 401


def test_node_cannot_impersonate_another_node(client):
    node_a = provision_node(client, "node-a", ["health_check"])
    provision_node(client, "node-b", ["health_check"])

    response = client.post(
        "/v1/nodes/node-b/heartbeat",
        headers=node_headers(node_a["token"]),
        json={"metrics": {}},
    )

    assert response.status_code == 401


def test_node_can_only_claim_supported_capabilities(client):
    node_a = provision_node(client, "node-a", ["health_check"])
    node_b = provision_node(client, "node-b", ["model_metadata"])

    task_response = client.post(
        "/v1/tasks",
        headers=admin_headers(),
        json={
            "task_type": "health_check",
            "payload": {},
        },
    )

    assert task_response.status_code == 200
    task_id = task_response.json()["task_id"]

    node_b_claim = client.post(
        "/v1/nodes/node-b/claim",
        headers=node_headers(node_b["token"]),
    )

    assert node_b_claim.status_code == 200
    assert node_b_claim.json()["task"] is None
    assert (
        node_b_claim.json()["lease_seconds"]
        == registry.DEFAULT_TASK_LEASE_SECONDS
    )

    node_a_claim = client.post(
        "/v1/nodes/node-a/claim",
        headers=node_headers(node_a["token"]),
    )

    assert node_a_claim.status_code == 200
    assert (
        node_a_claim.json()["lease_seconds"]
        == registry.DEFAULT_TASK_LEASE_SECONDS
    )
    assert node_a_claim.json()["task"]["task_id"] == task_id
    assert node_a_claim.json()["task"]["status"] == "running"


def test_only_task_owner_can_submit_result(client):
    node_a = provision_node(client, "node-a", ["health_check"])
    node_b = provision_node(client, "node-b", ["health_check"])

    task_response = client.post(
        "/v1/tasks",
        headers=admin_headers(),
        json={
            "task_type": "health_check",
            "payload": {},
        },
    )

    assert task_response.status_code == 200
    task_id = task_response.json()["task_id"]

    claim_response = client.post(
        "/v1/nodes/node-a/claim",
        headers=node_headers(node_a["token"]),
    )

    assert claim_response.status_code == 200
    assert claim_response.json()["task"]["task_id"] == task_id
    lease_id = claim_response.json()["task"]["lease_id"]

    rejected = client.post(
        f"/v1/nodes/node-b/tasks/{task_id}/result",
        headers=node_headers(node_b["token"]),
        json={"lease_id": lease_id, "result": {"ok": True}},
    )

    assert rejected.status_code == 404

    accepted = client.post(
        f"/v1/nodes/node-a/tasks/{task_id}/result",
        headers=node_headers(node_a["token"]),
        json={"lease_id": lease_id, "result": {"ok": True}},
    )

    assert accepted.status_code == 200
    assert accepted.json()["task"]["status"] == "completed"


def test_node_registration_rejects_unsupported_capability(client):
    response = client.post(
        "/v1/nodes/register",
        headers=admin_headers(),
        json={
            "node_id": "invalid-capability-node",
            "capabilities": ["unsupported_task"],
        },
    )

    assert response.status_code == 400
    assert "unsupported task type" in response.json()["detail"]


def test_oversized_result_is_rejected_without_completing_task(client):
    node = provision_node(client, "result-size-node", ["health_check"])

    created = client.post(
        "/v1/tasks",
        headers=admin_headers(),
        json={"task_type": "health_check", "payload": {}},
    )
    assert created.status_code == 200
    task_id = created.json()["task_id"]

    claimed = client.post(
        "/v1/nodes/result-size-node/claim",
        headers=node_headers(node["token"]),
    )
    assert claimed.status_code == 200
    lease_id = claimed.json()["task"]["lease_id"]

    response = client.post(
        f"/v1/nodes/result-size-node/tasks/{task_id}/result",
        headers=node_headers(node["token"]),
        json={
            "lease_id": lease_id,
            "result": {
                "data": "x" * registry.MAX_TASK_RESULT_BYTES,
            },
        },
    )

    assert response.status_code == 400

    stored = registry.get_task(task_id)
    assert stored["status"] == "running"
    assert stored["result"] is None


def test_task_creation_requires_admin_api_key(client):
    response = client.post(
        "/v1/tasks",
        json={
            "task_type": "health_check",
            "payload": {},
        },
    )

    assert response.status_code == 401


def test_revoked_node_token_is_rejected(client):
    provisioned = provision_node(
        client,
        "node-revoked",
        ["health_check"],
    )

    assert registry.revoke_node_token("node-revoked") is True
    assert registry.revoke_node_token("node-revoked") is False

    response = client.post(
        "/v1/nodes/node-revoked/heartbeat",
        headers=node_headers(provisioned["token"]),
        json={"metrics": {}},
    )

    assert response.status_code == 401


def test_registry_data_survives_module_reload(client):
    import importlib

    provisioned = provision_node(
        client,
        "persistent-node",
        ["health_check"],
    )

    task_response = client.post(
        "/v1/tasks",
        headers=admin_headers(),
        json={
            "task_type": "health_check",
            "payload": {"source": "persistence-test"},
        },
    )

    assert task_response.status_code == 200
    task_id = task_response.json()["task_id"]

    importlib.reload(registry)

    assert registry.verify_node_token(
        "persistent-node",
        provisioned["token"],
    )

    nodes = registry.list_nodes()
    assert any(node["node_id"] == "persistent-node" for node in nodes)

    task = registry.get_task(task_id)
    assert task["payload"]["source"] == "persistence-test"
    assert task["status"] == "queued"


def test_registry_storage_unavailable_returns_503(client, monkeypatch):
    def unavailable():
        raise RuntimeError("MongoDB is unavailable")

    monkeypatch.setattr(store, "_database", unavailable)

    response = client.get(
        "/v1/nodes",
        headers=admin_headers(),
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Distributed registry storage is unavailable."
    )


def test_node_auth_storage_unavailable_returns_503(client, monkeypatch):
    provisioned = provision_node(
        client,
        "node-storage-test",
        ["health_check"],
    )

    def unavailable():
        raise RuntimeError("MongoDB is unavailable")

    monkeypatch.setattr(store, "_database", unavailable)

    response = client.post(
        "/v1/nodes/node-storage-test/heartbeat",
        headers=node_headers(provisioned["token"]),
        json={"metrics": {}},
    )

    assert response.status_code == 503


def test_node_can_renew_its_task_lease(client):
    node = provision_node(client, "lease-owner", ["health_check"])

    created = client.post(
        "/v1/tasks",
        headers=admin_headers(),
        json={"task_type": "health_check", "payload": {}},
    )
    assert created.status_code == 200
    task_id = created.json()["task_id"]

    claimed = client.post(
        "/v1/nodes/lease-owner/claim",
        headers=node_headers(node["token"]),
    )
    assert claimed.status_code == 200

    old_expiry = claimed.json()["task"]["lease_expires_at"]
    lease_id = claimed.json()["task"]["lease_id"]

    renewed = client.post(
        f"/v1/nodes/lease-owner/tasks/{task_id}/lease",
        headers=node_headers(node["token"]),
        json={"lease_id": lease_id},
    )

    assert renewed.status_code == 200
    assert renewed.json()["ok"] is True
    assert renewed.json()["task"]["node_id"] == "lease-owner"
    assert renewed.json()["task"]["lease_expires_at"] > old_expiry


def test_other_node_cannot_renew_task_lease(client):
    owner = provision_node(client, "lease-owner", ["health_check"])
    other = provision_node(client, "lease-other", ["health_check"])

    created = client.post(
        "/v1/tasks",
        headers=admin_headers(),
        json={"task_type": "health_check", "payload": {}},
    )
    task_id = created.json()["task_id"]

    claimed = client.post(
        "/v1/nodes/lease-owner/claim",
        headers=node_headers(owner["token"]),
    )
    lease_id = claimed.json()["task"]["lease_id"]

    response = client.post(
        f"/v1/nodes/lease-other/tasks/{task_id}/lease",
        headers=node_headers(other["token"]),
        json={"lease_id": lease_id},
    )

    assert response.status_code == 404


def test_empty_lease_id_is_rejected_by_request_validation(client):
    node = provision_node(client, "empty-lease-node", ["health_check"])

    created = client.post(
        "/v1/tasks",
        headers=admin_headers(),
        json={"task_type": "health_check", "payload": {}},
    )
    task_id = created.json()["task_id"]

    claimed = client.post(
        "/v1/nodes/empty-lease-node/claim",
        headers=node_headers(node["token"]),
    )
    assert claimed.status_code == 200

    response = client.post(
        f"/v1/nodes/empty-lease-node/tasks/{task_id}/lease",
        headers=node_headers(node["token"]),
        json={"lease_id": ""},
    )

    assert response.status_code == 422
    assert registry.get_task(task_id)["status"] == "running"


def test_expired_task_lease_cannot_be_renewed(client):
    node = provision_node(client, "expired-owner", ["health_check"])

    created = client.post(
        "/v1/tasks",
        headers=admin_headers(),
        json={"task_type": "health_check", "payload": {}},
    )
    task_id = created.json()["task_id"]

    claimed = client.post(
        "/v1/nodes/expired-owner/claim",
        headers=node_headers(node["token"]),
    )
    lease_id = claimed.json()["task"]["lease_id"]

    _, tasks = registry._collections()
    tasks.update_one(
        {"task_id": task_id},
        {"$set": {"lease_expires_at": "2000-01-01T00:00:00+00:00"}},
    )

    response = client.post(
        f"/v1/nodes/expired-owner/tasks/{task_id}/lease",
        headers=node_headers(node["token"]),
        json={"lease_id": lease_id},
    )

    assert response.status_code == 404


def test_admin_node_list_marks_stale_nodes_offline(client):
    from datetime import datetime, timedelta, timezone

    provisioned = provision_node(
        client,
        "stale-api-node",
        ["health_check"],
    )

    nodes, _ = registry._collections()
    old_time = (
        datetime.now(timezone.utc) - timedelta(seconds=180)
    ).isoformat()

    nodes.update_one(
        {"node_id": "stale-api-node"},
        {"$set": {"last_seen": old_time}},
    )

    response = client.get(
        "/v1/nodes",
        headers=admin_headers(),
    )

    assert response.status_code == 200

    node = next(
        item
        for item in response.json()["nodes"]
        if item["node_id"] == "stale-api-node"
    )

    assert node["status"] == "offline"

@pytest.mark.parametrize(
    "body",
    [
        '{"metrics":{"value":NaN}}',
        '{"metrics":{"blob":"' + "x" * (registry.MAX_NODE_METRICS_BYTES + 1) + '"}}',
    ],
    ids=["nan", "oversized"],
)
def test_heartbeat_rejects_invalid_metrics_without_mutation(
    client,
    body,
):
    provisioned = provision_node(
        client,
        "heartbeat-validation-node",
        ["health_check"],
    )

    database = store._database()
    original_last_seen = "2020-01-01T00:00:00+00:00"
    original_metrics = {"previous": "preserved"}

    database.distributed_nodes.update_one(
        {"node_id": "heartbeat-validation-node"},
        {
            "$set": {
                "status": "offline",
                "last_seen": original_last_seen,
                "metrics": original_metrics,
            }
        },
    )

    response = client.post(
        "/v1/nodes/heartbeat-validation-node/heartbeat",
        headers={
            **node_headers(provisioned["token"]),
            "Content-Type": "application/json",
        },
        content=body,
    )

    assert response.status_code == 400

    stored = database.distributed_nodes.find_one(
        {"node_id": "heartbeat-validation-node"}
    )
    assert stored["status"] == "offline"
    assert stored["last_seen"] == original_last_seen
    assert stored["metrics"] == original_metrics

