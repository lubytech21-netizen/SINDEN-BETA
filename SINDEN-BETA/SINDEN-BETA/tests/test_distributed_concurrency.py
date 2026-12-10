from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import mongomock
import pytest

from sinden_beta import store
from sinden_beta.distributed import registry


@pytest.fixture
def isolated_database(monkeypatch):
    mongo_client = mongomock.MongoClient()
    database = mongo_client["sinden_concurrency_test"]

    monkeypatch.setattr(store, "_database", lambda: database)
    monkeypatch.setattr(
        registry,
        "_run_registry_transaction",
        lambda callback: callback(None),
    )

    yield database

    mongo_client.close()


def test_concurrent_workers_never_claim_same_task(isolated_database):
    worker_count = 12
    prefix = uuid4().hex

    # Provision 12 independent workers.
    node_ids = [
        f"concurrency-node-{prefix}-{i}"
        for i in range(worker_count)
    ]

    for node_id in node_ids:
        registry.provision_node(
            node_id=node_id,
            capabilities=["health_check"],
        )

    # Create 12 independent tasks.
    created_tasks = [
        registry.enqueue_task(
            "health_check",
            {"test_id": f"{prefix}-{i}"},
        )
        for i in range(worker_count)
    ]

    expected_task_ids = {
        task["task_id"] for task in created_tasks
    }

    # Synchronize workers so their claims begin together.
    barrier = Barrier(worker_count)

    def worker_claim(node_id):
        barrier.wait(timeout=10)
        return registry.claim_task(node_id)

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(worker_claim, node_id)
            for node_id in node_ids
        ]

        claimed_tasks = [
            future.result(timeout=20)
            for future in futures
        ]

    # Every worker should receive exactly one task.
    assert all(task is not None for task in claimed_tasks)

    claimed_task_ids = [
        task["task_id"] for task in claimed_tasks
    ]

    # No task may be claimed by two workers.
    assert len(claimed_task_ids) == len(set(claimed_task_ids))

    # All created tasks must have been claimed.
    assert set(claimed_task_ids) == expected_task_ids

    # All tasks must now be running.
    for task_id in expected_task_ids:
        task = registry.get_task(task_id)
        assert task["status"] == "running"

    # No additional queued task should remain.
    assert registry.claim_task(node_ids[0]) is None


def test_claimed_task_belongs_to_exactly_one_worker(isolated_database):
    prefix = uuid4().hex

    node_a = f"worker-a-{prefix}"
    node_b = f"worker-b-{prefix}"

    registry.provision_node(node_a, capabilities=["health_check"])
    registry.provision_node(node_b, capabilities=["health_check"])

    created = registry.enqueue_task(
        "health_check",
        {"test_id": prefix},
    )

    barrier = Barrier(2)

    def claim(node_id):
        barrier.wait(timeout=10)
        return registry.claim_task(node_id)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(claim, [node_a, node_b]))

    successful_claims = [
        result for result in results if result is not None
    ]

    assert len(successful_claims) == 1
    assert successful_claims[0]["task_id"] == created["task_id"]
    assert successful_claims[0]["node_id"] in {node_a, node_b}
