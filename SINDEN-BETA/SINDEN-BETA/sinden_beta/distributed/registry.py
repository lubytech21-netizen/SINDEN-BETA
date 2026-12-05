"""In-memory node registry and task queue for a single coordinator process."""
from datetime import datetime, timezone
from threading import RLock
from uuid import uuid4

_lock = RLock()
_nodes = {}
_tasks = {}

def utcnow():
    return datetime.now(timezone.utc).isoformat()

def register_node(node_id: str, base_url: str, capabilities: list[str] | None = None):
    with _lock:
        node = {
            "node_id": node_id,
            "base_url": base_url.rstrip("/"),
            "capabilities": capabilities or [],
            "status": "online",
            "last_seen": utcnow()
        }
        _nodes[node_id] = node
        return dict(node)

def heartbeat(node_id: str, metrics: dict | None = None):
    with _lock:
        if node_id not in _nodes:
            return None
        _nodes[node_id]["status"] = "online"
        _nodes[node_id]["last_seen"] = utcnow()
        _nodes[node_id]["metrics"] = metrics or {}
        return dict(_nodes[node_id])

def list_nodes():
    with _lock:
        return [dict(n) for n in _nodes.values()]

def enqueue_task(task_type: str, payload: dict):
    if task_type not in {"health_check", "model_metadata"}:
        raise ValueError("Unsupported task type.")
    task_id = str(uuid4())
    task = {
        "task_id": task_id,
        "task_type": task_type,
        "payload": payload,
        "status": "queued",
        "created_at": utcnow(),
        "result": None
    }
    with _lock:
        _tasks[task_id] = task
    return dict(task)

def claim_task(node_id: str):
    with _lock:
        for task in _tasks.values():
            if task["status"] == "queued":
                task["status"] = "running"
                task["node_id"] = node_id
                task["started_at"] = utcnow()
                return dict(task)
    return None

def finish_task(task_id: str, node_id: str, result: dict):
    with _lock:
        task = _tasks.get(task_id)
        if not task or task.get("node_id") != node_id or task["status"] != "running":
            return None
        task["status"] = "completed"
        task["result"] = result
        task["completed_at"] = utcnow()
        return dict(task)

def get_task(task_id: str):
    with _lock:
        task = _tasks.get(task_id)
        return dict(task) if task else None
