import httpx
import pytest

from sinden_beta.distributed.worker import _raise_for_worker_response


@pytest.mark.parametrize("status_code", [401, 403])
def test_worker_stops_on_authentication_failure(status_code):
    response = httpx.Response(
        status_code,
        request=httpx.Request("POST", "https://coordinator.test/heartbeat"),
    )

    with pytest.raises(SystemExit):
        _raise_for_worker_response(response)


def test_worker_retries_server_errors():
    response = httpx.Response(
        503,
        request=httpx.Request("POST", "https://coordinator.test/heartbeat"),
    )

    with pytest.raises(httpx.HTTPStatusError):
        _raise_for_worker_response(response)


def test_worker_accepts_success_response():
    response = httpx.Response(
        200,
        request=httpx.Request("POST", "https://coordinator.test/heartbeat"),
    )

    assert _raise_for_worker_response(response) is None


def run_lease_renewer(monkeypatch, status_code):
    import threading

    from sinden_beta.distributed import worker

    stop_event = threading.Event()
    auth_failed_event = threading.Event()
    lease_lost_event = threading.Event()
    lease_uncertain_event = threading.Event()
    calls = []

    class FakeClient:
        def __init__(self, **kwargs):
            self.headers = kwargs.get("headers")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, **kwargs):
            calls.append((url, self.headers, json))
            stop_event.set()
            return httpx.Response(
                status_code,
                request=httpx.Request("POST", url),
            )

    monkeypatch.setattr(worker.httpx, "Client", FakeClient)

    worker._renew_task_lease(
        "https://coordinator.test",
        "node-a",
        "task-123",
        "lease-abc",
        {"X-Node-Token": "test-token"},
        0,
        stop_event,
        auth_failed_event,
        lease_lost_event,
        lease_uncertain_event,
    )

    return (
        calls,
        auth_failed_event,
        lease_lost_event,
        lease_uncertain_event,
    )


def test_worker_renews_task_lease_successfully(monkeypatch):
    calls, auth_failed, lease_lost, lease_uncertain = run_lease_renewer(
        monkeypatch,
        200,
    )

    assert len(calls) == 1
    assert calls[0][0] == (
        "https://coordinator.test/v1/nodes/node-a/tasks/task-123/lease"
    )
    assert calls[0][1] == {"X-Node-Token": "test-token"}
    assert calls[0][2] == {"lease_id": "lease-abc"}
    assert not auth_failed.is_set()
    assert not lease_uncertain.is_set()
    assert not lease_lost.is_set()


def test_worker_stops_renewing_when_lease_is_lost(monkeypatch):
    calls, auth_failed, lease_lost, lease_uncertain = run_lease_renewer(
        monkeypatch,
        404,
    )

    assert len(calls) == 1
    assert lease_lost.is_set()
    assert not auth_failed.is_set()
    assert not lease_uncertain.is_set()


@pytest.mark.parametrize("status_code", [401, 403])
def test_worker_stops_renewing_on_authentication_failure(
    monkeypatch,
    status_code,
):
    calls, auth_failed, lease_lost, lease_uncertain = run_lease_renewer(
        monkeypatch,
        status_code,
    )

    assert len(calls) == 1
    assert auth_failed.is_set()
    assert not lease_lost.is_set()
    assert not lease_uncertain.is_set()





def test_worker_marks_lease_uncertain_on_server_error(monkeypatch):
    calls, auth_failed, lease_lost, lease_uncertain = run_lease_renewer(
        monkeypatch,
        500,
    )

    assert len(calls) == 1
    assert lease_uncertain.is_set()
    assert not auth_failed.is_set()
    assert not lease_lost.is_set()


def test_worker_discards_result_when_lease_renewal_thread_stays_alive(
    monkeypatch,
):
    from sinden_beta.distributed import worker

    calls = []
    claim_count = [0]
    task = {
        "task_id": "task-stuck-renewal",
        "lease_id": "lease-stuck-renewal",
        "task_type": "health_check",
    }

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, **kwargs):
            calls.append(url)
            request = httpx.Request("POST", url)

            if url.endswith("/heartbeat"):
                return httpx.Response(200, request=request)

            if url.endswith("/claim"):
                claim_count[0] += 1
                claimed_task = task if claim_count[0] == 1 else None
                return httpx.Response(
                    200,
                    json={"task": claimed_task, "lease_seconds": 60},
                    request=request,
                )

            raise AssertionError(f"Unexpected endpoint: {url}")

    class StuckThread:
        def __init__(self, target, args, **kwargs):
            pass

        def start(self):
            pass

        def join(self, timeout=None):
            assert timeout == 16.0

        def is_alive(self):
            return True

    class StopWorker(Exception):
        pass

    monkeypatch.setenv("SINDEN_COORDINATOR_URL", "https://coordinator.test")
    monkeypatch.setenv("SINDEN_NODE_ID", "node-a")
    monkeypatch.setenv("SINDEN_NODE_TOKEN", "test-token")
    monkeypatch.setenv("SINDEN_POLL_SECONDS", "1")
    monkeypatch.setenv("SINDEN_LEASE_RENEW_SECONDS", "0.001")

    monkeypatch.setattr(worker.httpx, "Client", FakeClient)
    monkeypatch.setattr(worker.threading, "Thread", StuckThread)
    class StopWorkerEvent:
        def is_set(self):
            return False

        def wait(self, timeout=None):
            raise StopWorker()

    with pytest.raises(StopWorker):
        worker.run_worker(stop_event=StopWorkerEvent())

    assert not any(url.endswith("/result") for url in calls)


def test_worker_discards_result_when_lease_renewal_connection_fails(
    monkeypatch,
):
    from sinden_beta.distributed import worker

    calls = []
    claim_count = [0]
    stop_event = worker.threading.Event()
    task = {
        "task_id": "task-network-test",
        "lease_id": "lease-network-test",
        "task_type": "health_check",
    }

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, **kwargs):
            calls.append(url)
            request = httpx.Request("POST", url)

            if url.endswith("/heartbeat"):
                return httpx.Response(200, request=request)

            if url.endswith("/claim"):
                claim_count[0] += 1
                if claim_count[0] > 1:
                    stop_event.set()

                claimed_task = task if claim_count[0] == 1 else None
                return httpx.Response(
                    200,
                    json={"task": claimed_task, "lease_seconds": 60},
                    request=request,
                )

            if url.endswith("/lease"):
                raise httpx.ConnectError(
                    "simulated network failure",
                    request=request,
                )

            raise AssertionError(f"Unexpected endpoint: {url}")

    class ImmediateThread:
        def __init__(self, target, args, **kwargs):
            self.target = target
            self.args = args

        def start(self):
            self.target(*self.args)

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return False

    monkeypatch.setenv("SINDEN_COORDINATOR_URL", "https://coordinator.test")
    monkeypatch.setenv("SINDEN_NODE_ID", "node-a")
    monkeypatch.setenv("SINDEN_NODE_TOKEN", "test-token")
    monkeypatch.setenv("SINDEN_POLL_SECONDS", "1")
    monkeypatch.setenv("SINDEN_LEASE_RENEW_SECONDS", "0.001")

    monkeypatch.setattr(worker.httpx, "Client", FakeClient)
    monkeypatch.setattr(worker.threading, "Thread", ImmediateThread)

    worker.run_worker(stop_event=stop_event)

    assert any(url.endswith("/lease") for url in calls)
    assert not any(url.endswith("/result") for url in calls)

@pytest.mark.parametrize(
    "env_name,invalid_value",
    [
        ("SINDEN_POLL_SECONDS", "nan"),
        ("SINDEN_POLL_SECONDS", "inf"),
        ("SINDEN_POLL_SECONDS", "-inf"),
        ("SINDEN_POLL_SECONDS", "0"),
        ("SINDEN_POLL_SECONDS", "-1"),
        ("SINDEN_LEASE_RENEW_SECONDS", "nan"),
        ("SINDEN_LEASE_RENEW_SECONDS", "inf"),
        ("SINDEN_LEASE_RENEW_SECONDS", "-inf"),
        ("SINDEN_LEASE_RENEW_SECONDS", "0"),
        ("SINDEN_LEASE_RENEW_SECONDS", "-1"),
    ],
)
def test_worker_rejects_invalid_timing_configuration(
    monkeypatch,
    env_name,
    invalid_value,
):
    from sinden_beta.distributed import worker

    monkeypatch.setenv("SINDEN_COORDINATOR_URL", "https://coordinator.test")
    monkeypatch.setenv("SINDEN_NODE_ID", "node-a")
    monkeypatch.setenv("SINDEN_NODE_TOKEN", "test-token")
    monkeypatch.setenv("SINDEN_POLL_SECONDS", "5")
    monkeypatch.setenv("SINDEN_LEASE_RENEW_SECONDS", "20")
    monkeypatch.setenv(env_name, invalid_value)

    with pytest.raises(ValueError):
        worker.run_worker()


@pytest.mark.parametrize(
    "task",
    [
        None,
        [],
        {},
        {"lease_id": "lease-a", "task_type": "health_check"},
        {"task_id": "task-a", "task_type": "health_check"},
        {"task_id": "task-a", "lease_id": "lease-a"},
        {
            "task_id": "task-a",
            "lease_id": "lease-a",
            "task_type": "unknown",
        },
        {
            "task_id": "",
            "lease_id": "lease-a",
            "task_type": "health_check",
        },
    ],
)
def test_worker_rejects_invalid_task(task):
    from sinden_beta.distributed.worker import _validate_task

    with pytest.raises(ValueError):
        _validate_task(task)


@pytest.mark.parametrize("task_type", ["health_check", "model_metadata"])
def test_worker_accepts_supported_task(task_type):
    from sinden_beta.distributed.worker import _validate_task

    task = {
        "task_id": "task-a",
        "lease_id": "lease-a",
        "task_type": task_type,
        "payload": {},
    }

    assert _validate_task(task) is task


@pytest.mark.parametrize(
    "claim_data",
    [
        [],
        {},
        {"lease_seconds": 60},
        {"task": None},
        {"task": None, "lease_seconds": 0},
        {"task": None, "lease_seconds": -1},
        {"task": None, "lease_seconds": 1.5},
        {"task": None, "lease_seconds": True},
        {"task": None, "lease_seconds": "60"},
    ],
)
def test_worker_rejects_invalid_claim_envelope(claim_data):
    from sinden_beta.distributed.worker import _validate_claim_response

    with pytest.raises(ValueError):
        _validate_claim_response(claim_data)


def test_worker_accepts_valid_claim_envelope():
    from sinden_beta.distributed.worker import _validate_claim_response

    assert _validate_claim_response({
        "task": None,
        "lease_seconds": 60,
    }) == (None, 60)


def test_worker_rejects_non_dict_claim_response(monkeypatch):
    from sinden_beta.distributed import worker

    calls = []
    stop_event = worker.threading.Event()

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, **kwargs):
            calls.append(url)

            if url.endswith("/claim"):
                stop_event.set()

            return httpx.Response(
                200,
                json=[],
                request=httpx.Request("POST", url),
            )

    monkeypatch.setenv("SINDEN_COORDINATOR_URL", "https://coordinator.test")
    monkeypatch.setenv("SINDEN_NODE_ID", "node-a")
    monkeypatch.setenv("SINDEN_NODE_TOKEN", "test-token")
    monkeypatch.setenv("SINDEN_POLL_SECONDS", "1")

    monkeypatch.setattr(worker.httpx, "Client", FakeClient)

    worker.run_worker(stop_event=stop_event)

    assert any(url.endswith("/claim") for url in calls)
    assert not any(url.endswith("/result") for url in calls)


def test_worker_discards_result_when_task_execution_fails(monkeypatch):
    from sinden_beta.distributed import worker

    calls = []
    count = [0]
    stop_event = worker.threading.Event()
    task = {
        "task_id": "task-fail",
        "lease_id": "lease-fail",
        "task_type": "health_check",
    }

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, **kwargs):
            calls.append(url)
            request = httpx.Request("POST", url)

            if url.endswith("/claim"):
                count[0] += 1
                if count[0] > 1:
                    stop_event.set()

                claimed = task if count[0] == 1 else None
                return httpx.Response(
                    200,
                    json={"task": claimed, "lease_seconds": 60},
                    request=request,
                )

            return httpx.Response(200, json={}, request=request)

    class FakeThread:
        def __init__(self, target, args, **kwargs):
            pass

        def start(self):
            pass

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return False

    monkeypatch.setenv("SINDEN_COORDINATOR_URL", "https://coordinator.test")
    monkeypatch.setenv("SINDEN_NODE_ID", "node-a")
    monkeypatch.setenv("SINDEN_NODE_TOKEN", "test-token")
    monkeypatch.setenv("SINDEN_POLL_SECONDS", "1")
    monkeypatch.setattr(worker.httpx, "Client", FakeClient)
    monkeypatch.setattr(worker.threading, "Thread", FakeThread)
    monkeypatch.setattr(
        worker,
        "_build_task_result",
        lambda task, node_id: (_ for _ in ()).throw(
            RuntimeError("test failure")
        ),
    )

    worker.run_worker(stop_event=stop_event)

    assert count[0] == 2
    assert not any(url.endswith("/result") for url in calls)




def test_worker_discards_result_when_claim_latency_consumes_lease(
    monkeypatch,
):
    from sinden_beta.distributed import worker

    clock = [100.0]
    calls = []
    stop_event = worker.threading.Event()
    task = {
        "task_id": "task-slow-claim",
        "lease_id": "lease-slow-claim",
        "task_type": "health_check",
    }

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, **kwargs):
            calls.append(url)
            request = httpx.Request("POST", url)

            if url.endswith("/heartbeat"):
                return httpx.Response(200, request=request)

            if url.endswith("/claim"):
                stop_event.set()
                clock[0] = 109.96
                return httpx.Response(
                    200,
                    json={"task": task, "lease_seconds": 10},
                    request=request,
                )

            if url.endswith("/result"):
                return httpx.Response(200, request=request)

            raise AssertionError(f"Unexpected endpoint: {url}")

    class ImmediateThread:
        def __init__(self, target, args, **kwargs):
            pass

        def start(self):
            pass

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return False

    monkeypatch.setenv("SINDEN_COORDINATOR_URL", "https://coordinator.test")
    monkeypatch.setenv("SINDEN_NODE_ID", "node-a")
    monkeypatch.setenv("SINDEN_NODE_TOKEN", "test-token")
    monkeypatch.setenv("SINDEN_POLL_SECONDS", "1")
    monkeypatch.setenv("SINDEN_LEASE_RENEW_SECONDS", "1")
    monkeypatch.setattr(worker.httpx, "Client", FakeClient)
    monkeypatch.setattr(worker.threading, "Thread", ImmediateThread)
    monkeypatch.setattr(worker.time, "monotonic", lambda: clock[0])

    worker.run_worker(stop_event=stop_event)

    assert any(url.endswith("/claim") for url in calls)
    assert not any(url.endswith("/result") for url in calls)


def test_worker_discards_result_when_execution_exceeds_lease(
    monkeypatch,
):
    from sinden_beta.distributed import worker

    clock = [100.0]
    calls = []
    stop_event = worker.threading.Event()
    task = {
        "task_id": "task-slow-execution",
        "lease_id": "lease-slow-execution",
        "task_type": "health_check",
    }

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, **kwargs):
            calls.append(url)
            request = httpx.Request("POST", url)

            if url.endswith("/heartbeat"):
                return httpx.Response(200, request=request)

            if url.endswith("/claim"):
                stop_event.set()
                return httpx.Response(
                    200,
                    json={"task": task, "lease_seconds": 5},
                    request=request,
                )

            if url.endswith("/result"):
                return httpx.Response(200, request=request)

            raise AssertionError(f"Unexpected endpoint: {url}")

    class ImmediateThread:
        def __init__(self, target, args, **kwargs):
            pass

        def start(self):
            pass

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return False

    def slow_task_result(task, node_id):
        clock[0] = 105.0
        return {"ok": True, "node_id": node_id}

    monkeypatch.setenv("SINDEN_COORDINATOR_URL", "https://coordinator.test")
    monkeypatch.setenv("SINDEN_NODE_ID", "node-a")
    monkeypatch.setenv("SINDEN_NODE_TOKEN", "test-token")
    monkeypatch.setenv("SINDEN_POLL_SECONDS", "1")
    monkeypatch.setenv("SINDEN_LEASE_RENEW_SECONDS", "1")
    monkeypatch.setattr(worker.httpx, "Client", FakeClient)
    monkeypatch.setattr(worker.threading, "Thread", ImmediateThread)
    monkeypatch.setattr(worker.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(worker, "_build_task_result", slow_task_result)

    worker.run_worker(stop_event=stop_event)

    assert any(url.endswith("/claim") for url in calls)
    assert not any(url.endswith("/result") for url in calls)

def test_worker_exits_without_heartbeat_when_shutdown_requested(monkeypatch):
    import threading
    from sinden_beta.distributed import worker

    stop_event = threading.Event()
    stop_event.set()

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, **kwargs):
            pytest.fail("Worker must not make requests after shutdown.")

    monkeypatch.setenv("SINDEN_COORDINATOR_URL", "https://coordinator.test")
    monkeypatch.setenv("SINDEN_NODE_ID", "node-a")
    monkeypatch.setenv("SINDEN_NODE_TOKEN", "test-token")
    monkeypatch.setattr(worker.httpx, "Client", FakeClient)

    worker.run_worker(stop_event=stop_event)


def test_worker_finishes_claimed_task_before_shutdown(monkeypatch):
    import threading
    from sinden_beta.distributed import worker

    stop_event = threading.Event()
    calls = []
    task = {
        "task_id": "task-shutdown",
        "lease_id": "lease-shutdown",
        "task_type": "health_check",
        "payload": {},
    }

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, **kwargs):
            calls.append((url, json))
            request = httpx.Request("POST", url)

            if url.endswith("/heartbeat"):
                return httpx.Response(200, request=request)

            if url.endswith("/claim"):
                # Simulate shutdown immediately after a task was claimed.
                stop_event.set()
                return httpx.Response(
                    200,
                    json={"task": task, "lease_seconds": 60},
                    request=request,
                )

            if url.endswith("/result"):
                return httpx.Response(200, request=request)

            raise AssertionError(f"Unexpected endpoint: {url}")

    class ImmediateThread:
        def __init__(self, target, args, **kwargs):
            self.alive = False

        def start(self):
            self.alive = False

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return self.alive

    monkeypatch.setenv("SINDEN_COORDINATOR_URL", "https://coordinator.test")
    monkeypatch.setenv("SINDEN_NODE_ID", "node-a")
    monkeypatch.setenv("SINDEN_NODE_TOKEN", "test-token")
    monkeypatch.setenv("SINDEN_POLL_SECONDS", "1")
    monkeypatch.setenv("SINDEN_LEASE_RENEW_SECONDS", "0.001")

    monkeypatch.setattr(worker.httpx, "Client", FakeClient)
    monkeypatch.setattr(worker.threading, "Thread", ImmediateThread)

    worker.run_worker(stop_event=stop_event)

    urls = [url for url, _ in calls]
    assert sum(url.endswith("/claim") for url in urls) == 1
    assert sum(url.endswith("/result") for url in urls) == 1
    assert urls[-1].endswith("/result")


def run_lease_renewer_with_sequence(monkeypatch, outcomes, wait_results):
    import threading

    from sinden_beta.distributed import worker

    calls = []
    auth_failed = threading.Event()
    lease_lost = threading.Event()
    lease_uncertain = threading.Event()

    class SequenceStopEvent:
        def __init__(self):
            self.results = iter(wait_results)

        def wait(self, timeout=None):
            return next(self.results, True)

    stop_event = SequenceStopEvent()

    class FakeClient:
        def __init__(self, **kwargs):
            self.headers = kwargs.get("headers")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, **kwargs):
            calls.append((url, self.headers, json))
            outcome = outcomes[len(calls) - 1]

            if isinstance(outcome, Exception):
                raise outcome

            return httpx.Response(
                outcome,
                request=httpx.Request("POST", url),
            )

    monkeypatch.setattr(worker.httpx, "Client", FakeClient)

    worker._renew_task_lease(
        "https://coordinator.test",
        "node-a",
        "task-123",
        "lease-abc",
        {"X-Node-Token": "test-token"},
        0,
        stop_event,
        auth_failed,
        lease_lost,
        lease_uncertain,
    )

    return calls, auth_failed, lease_lost, lease_uncertain


def test_lease_renewer_retries_server_errors_until_success(monkeypatch):
    calls, auth_failed, lease_lost, lease_uncertain = (
        run_lease_renewer_with_sequence(
            monkeypatch,
            [503, 503, 200],
            [False, False, False, True],
        )
    )

    assert len(calls) == 3
    assert not auth_failed.is_set()
    assert not lease_lost.is_set()
    assert not lease_uncertain.is_set()


def test_lease_renewer_retries_rate_limit_until_success(monkeypatch):
    calls, auth_failed, lease_lost, lease_uncertain = (
        run_lease_renewer_with_sequence(
            monkeypatch,
            [429, 200],
            [False, False, True],
        )
    )

    assert len(calls) == 2
    assert not auth_failed.is_set()
    assert not lease_lost.is_set()
    assert not lease_uncertain.is_set()


def test_lease_renewer_stops_after_three_transport_failures(monkeypatch):
    request = httpx.Request(
        "POST",
        "https://coordinator.test/v1/nodes/node-a/tasks/task-123/lease",
    )
    error = httpx.ConnectError("coordinator unavailable", request=request)

    calls, auth_failed, lease_lost, lease_uncertain = (
        run_lease_renewer_with_sequence(
            monkeypatch,
            [error, error, error],
            [False, False, False],
        )
    )

    assert len(calls) == 3
    assert not auth_failed.is_set()
    assert not lease_lost.is_set()
    assert lease_uncertain.is_set()


def test_lease_deadline_counts_claim_request_duration():
    from sinden_beta.distributed.worker import _LeaseDeadline

    deadline = _LeaseDeadline(
        started_at=100.0,
        lease_seconds=30,
    )

    assert deadline.remaining(now=100.0) == 30.0
    assert deadline.remaining(now=112.0) == 18.0
    assert deadline.remaining(now=130.0) == 0.0
    assert deadline.remaining(now=135.0) == 0.0


def test_lease_deadline_renewal_uses_request_start_time():
    from sinden_beta.distributed.worker import _LeaseDeadline

    deadline = _LeaseDeadline(
        started_at=100.0,
        lease_seconds=30,
    )

    # Renewal dimulai pada detik ke-120 dan respons diterima
    # pada detik ke-125. Deadline baru harus 120 + 30.
    deadline.renew(
        started_at=120.0,
        lease_seconds=30,
    )

    assert deadline.remaining(now=125.0) == 25.0
    assert deadline.remaining(now=150.0) == 0.0


def test_lease_deadline_never_returns_negative_remaining_time():
    from sinden_beta.distributed.worker import _LeaseDeadline

    deadline = _LeaseDeadline(
        started_at=10.0,
        lease_seconds=5,
    )

    assert deadline.remaining(now=16.0) == 0.0
    assert deadline.remaining(now=1000.0) == 0.0


def test_lease_renewer_stops_retrying_when_deadline_expires(monkeypatch):
    import threading

    from sinden_beta.distributed import worker

    calls = []
    remaining_values = iter([5.0, 5.0, 0.0])

    class FakeDeadline:
        def remaining(self):
            return next(remaining_values, 0.0)

    class FakeStopEvent:
        def wait(self, timeout=None):
            return False

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, **kwargs):
            calls.append(url)
            return httpx.Response(
                503,
                request=httpx.Request("POST", url),
            )

    monkeypatch.setattr(worker.httpx, "Client", FakeClient)

    auth_failed = threading.Event()
    lease_lost = threading.Event()
    lease_uncertain = threading.Event()

    worker._renew_task_lease(
        "https://coordinator.test",
        "node-a",
        "task-deadline",
        "lease-deadline",
        {"X-Node-Token": "test-token"},
        0,
        FakeStopEvent(),
        auth_failed,
        lease_lost,
        lease_uncertain,
        lease_deadline=FakeDeadline(),
        lease_seconds=30,
    )

    assert len(calls) == 1
    assert lease_uncertain.is_set()
    assert not auth_failed.is_set()
    assert not lease_lost.is_set()


def test_lease_renewer_refreshes_deadline_after_success(monkeypatch):
    import threading

    from sinden_beta.distributed import worker

    renewals = []
    calls = []

    class FakeDeadline:
        def remaining(self):
            return 10.0

        def renew_if_valid(self, started_at, lease_seconds, now=None):
            renewals.append((started_at, lease_seconds))
            return True

    class FakeStopEvent:
        def __init__(self):
            self.wait_calls = 0

        def wait(self, timeout=None):
            self.wait_calls += 1
            return self.wait_calls > 1

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None, **kwargs):
            calls.append(url)
            return httpx.Response(
                200,
                request=httpx.Request("POST", url),
            )

    monkeypatch.setattr(worker.httpx, "Client", FakeClient)

    auth_failed = threading.Event()
    lease_lost = threading.Event()
    lease_uncertain = threading.Event()

    worker._renew_task_lease(
        "https://coordinator.test",
        "node-a",
        "task-refresh",
        "lease-refresh",
        {"X-Node-Token": "test-token"},
        0,
        FakeStopEvent(),
        auth_failed,
        lease_lost,
        lease_uncertain,
        lease_deadline=FakeDeadline(),
        lease_seconds=30,
    )

    assert len(calls) == 1
    assert len(renewals) == 1
    assert renewals[0][0] > 0
    assert renewals[0][1] == 30
    assert not lease_uncertain.is_set()
    assert not auth_failed.is_set()
    assert not lease_lost.is_set()


def test_lease_deadline_rejects_renewal_after_expiry():
    from sinden_beta.distributed.worker import _LeaseDeadline

    deadline = _LeaseDeadline(
        started_at=100.0,
        lease_seconds=30,
    )

    assert not deadline.renew_if_valid(
        started_at=120.0,
        lease_seconds=30,
        now=130.0,
    )
    assert deadline.remaining(now=130.0) == 0.0


def test_lease_deadline_accepts_renewal_before_expiry():
    from sinden_beta.distributed.worker import _LeaseDeadline

    deadline = _LeaseDeadline(
        started_at=100.0,
        lease_seconds=30,
    )

    assert deadline.renew_if_valid(
        started_at=120.0,
        lease_seconds=30,
        now=125.0,
    )
    assert deadline.remaining(now=125.0) == 25.0
    assert deadline.remaining(now=150.0) == 0.0
