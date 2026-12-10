"""Safe worker loop with automatic task lease renewal."""

import math
import os
import platform
import socket
import threading
import time
from urllib.parse import quote

import httpx

from . import registry


class _LeaseDeadline:
    """Thread-safe monotonic deadline for a task lease."""

    def __init__(self, started_at, lease_seconds):
        self._lock = threading.Lock()
        self._deadline = started_at + lease_seconds

    def renew(self, started_at, lease_seconds):
        """Update the deadline using the renewal request start time."""
        with self._lock:
            self._deadline = started_at + lease_seconds

    def renew_if_valid(self, started_at, lease_seconds, now=None):
        """Renew only while the existing lease is still locally valid."""
        if now is None:
            now = time.monotonic()

        with self._lock:
            if now >= self._deadline:
                return False

            new_deadline = started_at + lease_seconds
            if new_deadline <= now:
                return False

            self._deadline = new_deadline
            return True

    def remaining(self, now=None):
        """Return non-negative remaining lease time."""
        if now is None:
            now = time.monotonic()

        with self._lock:
            return max(0.0, self._deadline - now)


def _raise_for_worker_response(response):
    """Stop on rejected credentials; raise other HTTP errors for retry."""
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (401, 403):
            raise SystemExit(
                "[SINDEN NODE] authentication rejected; worker stopped."
            ) from exc
        raise


def _renew_task_lease(
    coordinator,
    encoded_node_id,
    task_id,
    lease_id,
    headers,
    interval,
    stop_event,
    auth_failed_event,
    lease_lost_event,
    lease_uncertain_event,
    lease_deadline=None,
    lease_seconds=None,
):
    """Renew leases and fail closed when ownership becomes uncertain."""
    encoded_task_id = quote(task_id, safe="")
    transport_failures = 0
    retry_delay = 0.0

    def mark_uncertain(message):
        lease_uncertain_event.set()
        print(f"[SINDEN NODE] {message}", flush=True)

    try:
        with httpx.Client(timeout=15.0, headers=headers) as client:
            while True:
                remaining = None

                if lease_deadline is not None:
                    remaining = lease_deadline.remaining()
                    if remaining <= 0:
                        mark_uncertain(
                            "task lease deadline expired; result will not be submitted."
                        )
                        return

                wait_interval = interval
                if remaining is not None:
                    wait_interval = min(wait_interval, remaining)

                if retry_delay:
                    wait_interval = max(wait_interval, retry_delay)
                    if remaining is not None:
                        wait_interval = min(wait_interval, remaining)

                if stop_event.wait(wait_interval):
                    return

                if lease_deadline is not None:
                    remaining = lease_deadline.remaining()
                    if remaining <= 0:
                        mark_uncertain(
                            "task lease deadline expired; result will not be submitted."
                        )
                        return
                    request_timeout = min(15.0, remaining)
                else:
                    request_timeout = 15.0

                request_started = time.monotonic()

                try:
                    response = client.post(
                        f"{coordinator}/v1/nodes/{encoded_node_id}"
                        f"/tasks/{encoded_task_id}/lease",
                        json={"lease_id": lease_id},
                        timeout=request_timeout,
                    )

                    try:
                        _raise_for_worker_response(response)
                    except SystemExit:
                        auth_failed_event.set()
                        return
                    except httpx.HTTPStatusError as exc:
                        status = exc.response.status_code

                        if status == 404:
                            lease_lost_event.set()
                            print(
                                "[SINDEN NODE] task lease lost; "
                                "result will not be submitted.",
                                flush=True,
                            )
                            return

                        if status in (429, 503):
                            retry_delay = min(
                                max(interval, retry_delay * 2, 0.1),
                                1.0,
                            )
                            continue

                        mark_uncertain(
                            f"lease renewal HTTP {status}; "
                            "result will not be submitted."
                        )
                        return

                    transport_failures = 0
                    retry_delay = 0.0

                    if lease_deadline is not None:
                        if lease_seconds is None:
                            mark_uncertain(
                                "lease duration missing after renewal."
                            )
                            return

                        if not lease_deadline.renew_if_valid(
                            started_at=request_started,
                            lease_seconds=lease_seconds,
                        ):
                            mark_uncertain(
                                "lease renewal response arrived after the "
                                "local deadline; result will not be submitted."
                            )
                            return

                except httpx.TransportError as exc:
                    transport_failures += 1

                    if transport_failures < 3:
                        retry_delay = min(
                            max(interval, retry_delay * 2, 0.1),
                            1.0,
                        )
                        print(
                            f"[SINDEN NODE] lease renewal retry "
                            f"{transport_failures}/3: {exc}",
                            flush=True,
                        )
                        continue

                    mark_uncertain(
                        "three consecutive transport failures; "
                        "result will not be submitted."
                    )
                    return

                except Exception as exc:
                    mark_uncertain(
                        f"unexpected lease renewal error: {exc}"
                    )
                    return

    except Exception as exc:
        mark_uncertain(f"lease renewal client failed: {exc}")

def _validate_task(task):
    """Validate a claimed task before starting lease renewal or execution."""
    if not isinstance(task, dict):
        raise ValueError("Claimed task must be a dictionary.")

    for field in ("task_id", "lease_id", "task_type"):
        value = task.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Claimed task has an invalid {field}.")

    if task["task_type"] not in registry.SUPPORTED_TASK_TYPES:
        raise ValueError("Claimed task type is not supported.")

    return task


def _build_task_result(task, node_id):
    """Execute the currently supported lightweight task handlers."""
    if task["task_type"] == "health_check":
        return {"ok": True, "node_id": node_id}

    if task["task_type"] == "model_metadata":
        return {
            "node_id": node_id,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "architecture": platform.machine(),
        }

    return {
        "ok": False,
        "error": "Task type not allowed.",
    }



def _validate_claim_response(claim_data):
    """Validate task claim envelope and lease duration."""
    if not isinstance(claim_data, dict):
        raise ValueError("Claim response must be a dictionary.")

    if "task" not in claim_data or "lease_seconds" not in claim_data:
        raise ValueError("Claim response is missing required fields.")

    lease_seconds = claim_data["lease_seconds"]
    if (
        isinstance(lease_seconds, bool)
        or not isinstance(lease_seconds, int)
        or lease_seconds <= 0
    ):
        raise ValueError("lease_seconds must be a positive integer.")

    task = claim_data["task"]
    if task is not None:
        _validate_task(task)

    return task, lease_seconds


def run_worker(stop_event=None):
    """Run the authenticated worker until shutdown is requested."""
    if stop_event is None:
        stop_event = threading.Event()

    if stop_event.is_set():
        return

    coordinator = os.environ["SINDEN_COORDINATOR_URL"].rstrip("/")
    node_id = os.getenv("SINDEN_NODE_ID", socket.gethostname())
    node_token = os.environ["SINDEN_NODE_TOKEN"]

    if not node_id.strip():
        raise ValueError("SINDEN_NODE_ID cannot be empty.")

    if not node_token.strip():
        raise ValueError("SINDEN_NODE_TOKEN cannot be empty.")

    poll_seconds = float(os.getenv("SINDEN_POLL_SECONDS", "5"))
    if not math.isfinite(poll_seconds) or poll_seconds <= 0:
        raise ValueError(
            "SINDEN_POLL_SECONDS must be a finite number greater than zero."
        )

    lease_renew_seconds = float(
        os.getenv("SINDEN_LEASE_RENEW_SECONDS", "20")
    )
    if not math.isfinite(lease_renew_seconds) or lease_renew_seconds <= 0:
        raise ValueError(
            "SINDEN_LEASE_RENEW_SECONDS must be a finite number greater than zero."
        )

    encoded_node_id = quote(node_id, safe="")
    headers = {"X-Node-Token": node_token}

    with httpx.Client(timeout=15.0, headers=headers) as client:
        while not stop_event.is_set():
            try:
                heartbeat = client.post(
                    f"{coordinator}/v1/nodes/{encoded_node_id}/heartbeat",
                    json={"metrics": {"platform": platform.platform()}},
                )
                _raise_for_worker_response(heartbeat)

                claim_started_at = time.monotonic()
                response = client.post(
                    f"{coordinator}/v1/nodes/{encoded_node_id}/claim"
                )
                _raise_for_worker_response(response)

                try:
                    claim_data = response.json()
                    task, lease_seconds = _validate_claim_response(claim_data)
                except (ValueError, TypeError) as exc:
                    print(
                        f"[SINDEN NODE] invalid claim response: {exc}",
                        flush=True,
                    )
                    if not stop_event.is_set():
                        stop_event.wait(poll_seconds)
                    continue

                if task is not None:
                    lease_deadline = _LeaseDeadline(
                        started_at=claim_started_at,
                        lease_seconds=lease_seconds,
                    )

                    renew_stop_event = threading.Event()
                    auth_failed_event = threading.Event()
                    lease_lost_event = threading.Event()
                    lease_uncertain_event = threading.Event()

                    renewer = threading.Thread(
                        target=_renew_task_lease,
                        args=(
                            coordinator,
                            encoded_node_id,
                            task["task_id"],
                            task["lease_id"],
                            headers,
                            min(lease_renew_seconds, lease_seconds / 3),
                            renew_stop_event,
                            auth_failed_event,
                            lease_lost_event,
                            lease_uncertain_event,
                            lease_deadline,
                            lease_seconds,
                        ),
                        name=f"sinden-lease-{task['task_id']}",
                        daemon=True,
                    )
                    renewer.start()

                    task_execution_failed = False
                    try:
                        result = _build_task_result(task, node_id)
                    except Exception as exc:
                        task_execution_failed = True
                        result = None
                        print(
                            f"[SINDEN NODE] task execution failed: {exc}",
                            flush=True,
                        )
                    finally:
                        renew_stop_event.set()
                        renewer.join(timeout=16.0)

                        if renewer.is_alive():
                            lease_uncertain_event.set()
                            print(
                                "[SINDEN NODE] lease renewal thread did not "
                                "stop; discarding task result.",
                                flush=True,
                            )

                    if task_execution_failed:
                        continue

                    if auth_failed_event.is_set():
                        raise SystemExit(
                            "[SINDEN NODE] authentication rejected; worker stopped."
                        )

                    if lease_lost_event.is_set():
                        print(
                            "[SINDEN NODE] lease lost; discarding task result.",
                            flush=True,
                        )
                    elif lease_uncertain_event.is_set():
                        print(
                            "[SINDEN NODE] lease ownership uncertain; "
                            "discarding task result.",
                            flush=True,
                        )
                    elif lease_deadline.remaining() <= 0.05:
                        lease_uncertain_event.set()
                        print(
                            "[SINDEN NODE] task lease expired or too close "
                            "to expiry; discarding task result.",
                            flush=True,
                        )
                    else:
                        result_response = client.post(
                            f"{coordinator}/v1/nodes/{encoded_node_id}"
                            f"/tasks/{quote(task['task_id'], safe='')}/result",
                            json={
                                "lease_id": task["lease_id"],
                                "result": result,
                            },
                        )
                        _raise_for_worker_response(result_response)

            except httpx.HTTPStatusError as exc:
                print(
                    f"[SINDEN NODE] coordinator returned HTTP "
                    f"{exc.response.status_code}; retrying.",
                    flush=True,
                )

            except httpx.TransportError as exc:
                print(
                    f"[SINDEN NODE] coordinator unavailable: {exc}",
                    flush=True,
                )

            if not stop_event.is_set():
                stop_event.wait(poll_seconds)


if __name__ == "__main__":
    run_worker()
