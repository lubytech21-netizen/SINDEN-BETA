"""Safe worker loop: only executes explicitly allowlisted built-in task types."""
import os
import platform
import socket
import time
import httpx

def run_worker():
    coordinator = os.environ["SINDEN_COORDINATOR_URL"].rstrip("/")
    node_id = os.getenv("SINDEN_NODE_ID", socket.gethostname())
    api_key = os.environ["SINDEN_API_KEY"]
    headers = {"X-API-Key": api_key}
    capabilities = ["health_check", "model_metadata"]

    with httpx.Client(timeout=15.0, headers=headers) as client:
        client.post(
            f"{coordinator}/v1/nodes/register",
            json={
                "node_id": node_id,
                "base_url": os.getenv("SINDEN_NODE_PUBLIC_URL", ""),
                "capabilities": capabilities
            }
        ).raise_for_status()

        while True:
            try:
                client.post(
                    f"{coordinator}/v1/nodes/{node_id}/heartbeat",
                    json={"metrics": {"platform": platform.platform()}},
                ).raise_for_status()

                response = client.post(
                    f"{coordinator}/v1/nodes/{node_id}/claim"
                )
                response.raise_for_status()
                task = response.json().get("task")

                if task:
                    if task["task_type"] == "health_check":
                        result = {"ok": True, "node_id": node_id}
                    elif task["task_type"] == "model_metadata":
                        result = {
                            "node_id": node_id,
                            "platform": platform.platform(),
                            "python": platform.python_version(),
                            "architecture": platform.machine()
                        }
                    else:
                        result = {"ok": False, "error": "Task type not allowed."}

                    client.post(
                        f"{coordinator}/v1/nodes/{node_id}/tasks/{task['task_id']}/result",
                        json={"result": result}
                    ).raise_for_status()
            except Exception as exc:
                print(f"[SINDEN NODE] coordinator unavailable: {exc}", flush=True)

            time.sleep(float(os.getenv("SINDEN_POLL_SECONDS", "5")))

if __name__ == "__main__":
    run_worker()
