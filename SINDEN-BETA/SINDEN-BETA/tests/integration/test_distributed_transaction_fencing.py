import os
import threading
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from pymongo import MongoClient

from sinden_beta import store
from sinden_beta.distributed import registry


TEST_URI = os.getenv("SINDEN_TEST_MONGODB_URI", "").strip()
TEST_DATABASE = os.getenv("SINDEN_TEST_MONGODB_DATABASE", "").strip()

pytestmark = pytest.mark.skipif(
    not TEST_URI or not TEST_DATABASE,
    reason="Dedicated MongoDB integration-test environment is not configured.",
)


@pytest.fixture
def real_mongodb(monkeypatch):
    app_uri = os.getenv("MONGODB_URI", "").strip()
    app_database = os.getenv("MONGODB_DATABASE", "sinden_beta").strip()

    if not TEST_URI.startswith(("mongodb://", "mongodb+srv://")):
        pytest.fail("Invalid dedicated test MongoDB URI.")

    if TEST_URI == app_uri:
        pytest.fail(
            "Test URI must use a separate test-specific database credential."
        )

    if TEST_DATABASE != "sinden_beta_security_test" and not TEST_DATABASE.startswith("sinden_beta_security_test_"):
        pytest.fail("Refusing database outside the dedicated test prefix.")

    if TEST_DATABASE == app_database:
        pytest.fail("Test database must differ from the application database.")

    client = MongoClient(
        TEST_URI,
        serverSelectionTimeoutMS=5000,
        connectTimeoutMS=5000,
        appname="SINDEN-BETA-SECURITY-TEST",
    )

    database = client[TEST_DATABASE]
    created_nodes = []
    created_tasks = []

    try:
        client.admin.command("ping")
        hello = client.admin.command("hello")

        if not hello.get("setName"):
            pytest.fail(
                "MongoDB test target is not a replica set; "
                "transaction tests require a replica set."
            )

        monkeypatch.setattr(store, "_database", lambda: database)
        monkeypatch.setattr(registry, "_indexed_database", None)

        yield {
            "database": database,
            "nodes": created_nodes,
            "tasks": created_tasks,
        }

    finally:
        if created_nodes:
            database.distributed_nodes.delete_many(
                {"node_id": {"$in": created_nodes}}
            )

        if created_tasks:
            database.distributed_tasks.delete_many(
                {"task_id": {"$in": created_tasks}}
            )

        client.close()


def create_node(context):
    node_id = f"it-node-{uuid4().hex}"

    provisioned = registry.provision_node(
        node_id,
        capabilities=["health_check"],
    )

    context["nodes"].append(node_id)

    assert provisioned["token"]
    assert provisioned["node"]["node_id"] == node_id

    return node_id


def create_task(context):
    task = registry.enqueue_task(
        "health_check",
        {"integration_test": True},
    )

    context["tasks"].append(task["task_id"])
    return task


def create_claimed_task(context):
    node_id = create_node(context)
    task = create_task(context)

    claimed = registry.claim_task(node_id)

    assert claimed is not None
    assert claimed["task_id"] == task["task_id"]
    assert claimed["status"] == "running"

    return node_id, claimed


def race_operations(operation_a, operation_b):
    barrier = threading.Barrier(2)

    def execute(operation):
        barrier.wait(timeout=10)
        return operation()

    with ThreadPoolExecutor(max_workers=2) as executor:
        future_a = executor.submit(execute, operation_a)
        future_b = executor.submit(execute, operation_b)

        return future_a.result(timeout=30), future_b.result(timeout=30)


def test_transaction_claim_is_fenced_against_revocation(real_mongodb):
    context = real_mongodb
    node_id = create_node(context)
    task = create_task(context)

    claimed, revoked = race_operations(
        lambda: registry.claim_task(node_id),
        lambda: registry.revoke_node_token(node_id),
    )

    assert revoked is True

    stored = registry.get_task(task["task_id"])
    node = context["database"].distributed_nodes.find_one(
        {"node_id": node_id}
    )

    assert node["status"] == "revoked"

    if claimed is None:
        assert stored["status"] == "queued"
    else:
        assert stored["status"] == "running"
        assert stored["node_id"] == node_id

        assert registry.renew_task_lease(
            task["task_id"],
            node_id,
            claimed["lease_id"],
        ) is None

        assert registry.finish_task(
            task["task_id"],
            node_id,
            claimed["lease_id"],
            {"should_not_finish": True},
        ) is None


def test_transaction_renew_is_fenced_against_revocation(real_mongodb):
    context = real_mongodb
    node_id, task = create_claimed_task(context)

    renewed, revoked = race_operations(
        lambda: registry.renew_task_lease(
            task["task_id"],
            node_id,
            task["lease_id"],
        ),
        lambda: registry.revoke_node_token(node_id),
    )

    assert revoked is True

    stored = registry.get_task(task["task_id"])
    assert stored["status"] == "running"
    assert stored["node_id"] == node_id

    # Regardless of which operation committed first, no worker
    # operation may proceed after revocation has completed.
    assert registry.renew_task_lease(
        task["task_id"],
        node_id,
        task["lease_id"],
    ) is None

    if renewed is not None:
        assert renewed["status"] == "running"


def test_transaction_finish_is_fenced_against_revocation(real_mongodb):
    context = real_mongodb
    node_id, task = create_claimed_task(context)
    result = {"integration_test": "completed"}

    finished, revoked = race_operations(
        lambda: registry.finish_task(
            task["task_id"],
            node_id,
            task["lease_id"],
            result,
        ),
        lambda: registry.revoke_node_token(node_id),
    )

    assert revoked is True

    stored = registry.get_task(task["task_id"])
    assert stored["status"] in {"running", "completed"}

    if finished is not None:
        assert stored["status"] == "completed"
        assert stored["result"] == result
    else:
        assert stored["status"] == "running"

    # A revoked worker cannot complete an unfinished task.
    assert registry.finish_task(
        task["task_id"],
        node_id,
        task["lease_id"],
        {"should_not_finish": True},
    ) is None

def test_transaction_renewal_is_fenced_against_expired_task_recovery(
    real_mongodb,
):
    from datetime import datetime

    context = real_mongodb
    node_id, task = create_claimed_task(context)

    old_expiry = datetime.fromisoformat(task["lease_expires_at"])

    # Treat the original expiry as the recovery cutoff.
    # A successful renewal moves expiry beyond this cutoff.
    recovery_now = task["lease_expires_at"]

    renewed, recovery = race_operations(
        lambda: registry.renew_task_lease(
            task["task_id"],
            node_id,
            task["lease_id"],
        ),
        lambda: registry.recover_expired_tasks(now=recovery_now),
    )

    stored = registry.get_task(task["task_id"])

    if renewed is not None:
        # Renewal won: recovery must not overwrite the newer lease.
        assert recovery == {"recovered": 0, "failed": 0}
        assert stored["status"] == "running"
        assert datetime.fromisoformat(
            stored["lease_expires_at"]
        ) > old_expiry
        assert stored["lease_id"] == task["lease_id"]
    else:
        # Recovery won: the old lease must no longer be renewable.
        assert recovery == {"recovered": 1, "failed": 0}
        assert stored["status"] == "queued"
        assert "node_id" not in stored
        assert "lease_id" not in stored
        assert "lease_expires_at" not in stored

