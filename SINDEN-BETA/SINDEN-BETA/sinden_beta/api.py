import asyncio
from collections import deque
from contextlib import asynccontextmanager
import hashlib
import os
from pathlib import Path
import secrets
import threading
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Header, Depends, Request
from pydantic import BaseModel, Field

from .config import SindenConfig, estimate_parameter_count
from .agent.planner import SindenPlanner
from .agent.context_factory import create_context_engine
from .agent.memory_context import MemoryContextBuilder
from . import store, firebase_store
from .distributed import registry, scheduler
from sinden.agent.orchestration.journal import ExecutionJournal, default_journal_path
from sinden.agent.orchestration.reconciler import ExecutionReconciler
from sinden.runtime.bootstrap import build_model_runtime

load_dotenv()

execution_reconciler = ExecutionReconciler({})

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "sinden_beta_546b.json"
config = SindenConfig.from_file(CONFIG_PATH)
planner = SindenPlanner()
context_engine = create_context_engine(CONFIG_PATH.parent / "context.yaml")
memory_context_builder = MemoryContextBuilder(store, context_engine)


class InferenceRateLimiter:
    """Thread-safe, per-process inference limiter."""

    def __init__(self, *, limit: int = 10, window_seconds: float = 60.0):
        self.limit = limit
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._requests: dict[str, deque[float]] = {}
        self._in_flight: dict[str, int] = {}

    def acquire(self, user_id: str) -> bool:
        now = time.monotonic()
        with self._lock:
            timestamps = self._requests.setdefault(user_id, deque())
            while timestamps and now - timestamps[0] >= self.window_seconds:
                timestamps.popleft()
            if len(timestamps) >= self.limit:
                return False
            if self._in_flight.get(user_id, 0) >= 1:
                return False
            timestamps.append(now)
            self._in_flight[user_id] = self._in_flight.get(user_id, 0) + 1
            return True

    def release(self, user_id: str) -> None:
        with self._lock:
            active = self._in_flight.get(user_id, 0)
            if active <= 1:
                self._in_flight.pop(user_id, None)
            else:
                self._in_flight[user_id] = active - 1


inference_limiter = InferenceRateLimiter(limit=10, window_seconds=60.0)


def derive_internal_session_id(uid: str, public_session_id: str) -> str:
    """Create an opaque, server-derived session namespace."""
    material = f"{uid}\0{public_session_id}".encode("utf-8")
    digest = hashlib.sha256(material).hexdigest()
    return f"owner-session:{digest}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    recovery_stop = None
    recovery_tasks: list[asyncio.Task] = []
    journal_stop = None
    journal_tasks: list[asyncio.Task] = []
    app.state.model_runtime = None
    journal = ExecutionJournal(default_journal_path())
    app.state.journal = journal

    try:
        # Local SQLite reconciliation is independent of MongoDB availability.
        journal_stop, journal_tasks = (
            scheduler.start_journal_reconciliation_scheduler(
                journal=journal,
                reconcile=execution_reconciler,
            )
        )

        mongodb_connected = False
        try:
            mongodb_connected = store.connect_mongodb()
        except Exception as exc:
            print(f"[SINDEN-BETA] MongoDB unavailable: {exc}")

        if mongodb_connected:
            recovery_stop, recovery_tasks = (
                scheduler.start_recovery_scheduler()
            )
            print("[SINDEN-BETA] Distributed recovery started.")
        else:
            print(
                "[SINDEN-BETA] Distributed recovery disabled: "
                "MongoDB not connected."
            )

        if not firebase_store.initialize_firebase():
            print("[SINDEN-BETA] Firebase unavailable.")

        try:
            app.state.model_runtime = build_model_runtime(
                ROOT / "configs" / "model_selection.json"
            )
            print("[SINDEN-BETA] Inference runtime initialized.")
        except Exception as exc:
            print(
                "[SINDEN-BETA] Inference runtime unavailable: "
                f"{type(exc).__name__}"
            )

        yield
    finally:
        if recovery_stop is not None:
            recovery_stop.set()
        if journal_stop is not None:
            journal_stop.set()

        try:
            all_tasks = recovery_tasks + journal_tasks
            if all_tasks:
                results = await asyncio.gather(
                    *all_tasks, return_exceptions=True
                )
                for result in results:
                    if isinstance(result, BaseException):
                        raise result
            print("[SINDEN-BETA] Background schedulers stopped.")
        finally:
            try:
                runtime = getattr(app.state, "model_runtime", None)
                if runtime is not None:
                    try:
                        runtime.close()
                    finally:
                        app.state.model_runtime = None
            finally:
                try:
                    store.close_mongodb()
                finally:
                    try:
                        journal.close()
                    finally:
                        if getattr(app.state, "journal", None) is journal:
                            delattr(app.state, "journal")


app = FastAPI(
    title="SINDEN-BETA API",
    version="0.2.0",
    lifespan=lifespan,
)

def require_firebase_user(
    authorization: str | None = Header(default=None),
):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Firebase bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = authorization[7:].strip()
    if not token:
        raise HTTPException(
            status_code=401,
            detail="Firebase bearer token is empty.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        claims = firebase_store.verify_firebase_id_token(token)
    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="Firebase Authentication is unavailable.",
        )
    except PermissionError:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired Firebase ID token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    uid = claims.get("uid")
    if not isinstance(uid, str) or not uid:
        raise HTTPException(
            status_code=401,
            detail="Firebase token has no valid UID.",
        )

    return {"uid": uid, "claims": claims}



def require_owner_inference_user(current_user: dict) -> dict:
    """Restrict inference to the Firebase-authenticated owner UID."""
    expected_uid = os.getenv("SINDEN_OWNER_ID", "").strip()
    actual_uid = current_user.get("uid") if isinstance(current_user, dict) else None

    if not expected_uid:
        raise HTTPException(
            status_code=503,
            detail="Owner-only inference is not configured.",
        )

    if not isinstance(actual_uid, str) or not actual_uid:
        raise HTTPException(status_code=401, detail="Authenticated UID is invalid.")

    if not secrets.compare_digest(actual_uid, expected_uid):
        raise HTTPException(status_code=403, detail="Inference is owner-only.")

    return current_user


def require_api_key(x_api_key: str | None = Header(default=None)):
    import secrets

    expected = os.getenv("SINDEN_API_KEY", "").strip()

    if not expected:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured.",
        )

    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
        )

    return True


def _record_to_dict(record) -> dict:
    st = record.state
    return {"trace_id": record.identity.trace_id,
            "iteration": record.identity.iteration,
            "call_index": record.identity.call_index,
            "state": getattr(st, "value", st),
            "result": record.result,
            "note": getattr(record, "note", None),
            "created_at": record.created_at,
            "updated_at": record.updated_at}


@app.get("/v1/journal/pending", dependencies=[Depends(require_api_key)])
def journal_pending(request: Request, trace_id: str | None = None):
    journal = request.app.state.journal
    recs = journal.list_non_terminal(trace_id=trace_id)
    return {"count": len(recs), "records": [_record_to_dict(r) for r in recs]}


@app.get("/v1/journal/outcome-unknown", dependencies=[Depends(require_api_key)])
def journal_outcome_unknown(request: Request, trace_id: str | None = None):
    journal = request.app.state.journal
    recs = journal.pending_outcome_unknown(trace_id=trace_id)
    return {"count": len(recs), "records": [_record_to_dict(r) for r in recs]}




class PlanRequest(BaseModel):
    goal: str = Field(min_length=1, max_length=4000)

class MemoryRequest(BaseModel):
    content: str = Field(min_length=1, max_length=12000)
    kind: str = Field(default="note", max_length=64)
    metadata: dict = Field(default_factory=dict)


class MemorySearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    limit: int = Field(default=20, ge=1, le=100)


class MessageRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    role: str = Field(pattern="^user$")
    content: str = Field(min_length=1, max_length=12000)


class ContextPrepareRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=1, max_length=1000)
    memory_limit: int = Field(default=10, ge=1, le=100)
    history_limit: int = Field(default=100, ge=1, le=500)


class InferenceRequest(BaseModel):
    model_config = {"extra": "forbid"}

    session_id: str = Field(min_length=1, max_length=128)
    prompt: str = Field(min_length=1, max_length=4000)
    max_tokens: int = Field(default=512, ge=16, le=1024)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


def _registry_call(operation, *args, **kwargs):
    """Translate registry storage outages into HTTP 503 responses."""
    from pymongo.errors import PyMongoError

    try:
        return operation(*args, **kwargs)
    except (RuntimeError, PyMongoError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Distributed registry storage is unavailable.",
        ) from exc


def require_node_auth(
    node_id: str,
    x_node_token: str | None = Header(default=None),
):
    if not x_node_token:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing node credential.",
        )

    valid = _registry_call(registry.verify_node_token, node_id, x_node_token)
    if not valid:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing node credential.",
        )

    return node_id


@app.get("/health")
def health():
    return {
        "ok": True,
        "service": "sinden-beta-api",
        "weights_loaded": False,
        "mongodb": store.mongodb_status(),
        "firebase": firebase_store.firebase_status()
    }

@app.get("/v1/model")
def model_info():
    return {
        "name": config.model_name,
        "version": config.model_version,
        "architecture": config.architecture,
        "target_parameters": config.target_parameters,
        "estimated_parameters": estimate_parameter_count(config),
        "weights_loaded": False,
        "note": "Architecture scaffold only; trained checkpoint is not included."
    }

@app.post("/v1/agent/plan")
def agent_plan(request: PlanRequest, _: bool = Depends(require_api_key)):
    try:
        return planner.plan(request.goal)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@app.post("/v1/inference")
def inference(
    request: InferenceRequest,
    current_user: dict = Depends(require_firebase_user),
):
    owner = require_owner_inference_user(current_user)
    uid = owner["uid"]

    if not request.session_id.strip() or not request.prompt.strip():
        raise HTTPException(
            status_code=422,
            detail="session_id and prompt must contain non-whitespace text.",
        )

    runtime = getattr(app.state, "model_runtime", None)
    if runtime is None:
        raise HTTPException(
            status_code=503,
            detail="Inference runtime is unavailable.",
        )

    if not inference_limiter.acquire(uid):
        raise HTTPException(
            status_code=429,
            detail="Inference rate or concurrency limit exceeded.",
            headers={"Retry-After": "60"},
        )

    internal_session_id = derive_internal_session_id(uid, request.session_id)
    try:
        try:
            result = runtime.agent.run(
                request.prompt.strip(),
                session_id=internal_session_id,
                scope="project",
                system_prompt=(
                    "You are SINDEN-BETA, a helpful AI assistant. "
                    "Answer clearly and accurately. Do not claim to execute "
                    "external actions or tools."
                ),
                max_tokens=request.max_tokens,
                temperature=request.temperature,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail="The inference provider could not complete the request.",
            ) from exc

        if not result.succeeded or result.response is None:
            raise HTTPException(
                status_code=502,
                detail="The inference task did not complete successfully.",
            )

        if result.response.tool_calls:
            raise HTTPException(
                status_code=502,
                detail="Tool calls are disabled for this inference endpoint.",
            )

        return {
            "session_id": request.session_id,
            "text": result.response.text,
            "provider": result.response.provider,
            "model_id": result.response.model_id,
            "token_usage": result.token_usage,
            "status": "succeeded",
        }
    finally:
        inference_limiter.release(uid)


@app.post("/v1/memory")
def create_memory(
    request: MemoryRequest,
    current_user: dict = Depends(require_firebase_user),
):
    try:
        memory_id = store.save_memory(
            current_user["uid"],
            request.content,
            request.kind,
            request.metadata,
        )
        return {"ok": True, "memory_id": memory_id}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/v1/memory")
def list_memories(
    limit: int = 50,
    current_user: dict = Depends(require_firebase_user),
):
    try:
        return {
            "items": store.get_memories(current_user["uid"], limit)
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/v1/memory/search")
def search_memory(
    request: MemorySearchRequest,
    current_user: dict = Depends(require_firebase_user),
):
    try:
        return {
            "items": store.search_memories(
                current_user["uid"],
                request.query,
                request.limit,
            )
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/v1/context/prepare")
def prepare_context(
    request: ContextPrepareRequest,
    current_user: dict = Depends(require_firebase_user),
):
    try:
        result = memory_context_builder.build(
            user_id=current_user["uid"],
            session_id=request.session_id,
            query=request.query,
            system_prompt="You are SINDEN-BETA, an AI assistant.",
            memory_limit=request.memory_limit,
            history_limit=request.history_limit,
        )
        return {"ok": True, **result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/v1/conversations")
def create_message(
    request: MessageRequest,
    current_user: dict = Depends(require_firebase_user),
):
    try:
        message_id = store.save_message(
            request.session_id,
            request.role,
            request.content,
            current_user["uid"],
        )
        return {"ok": True, "message_id": message_id}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/v1/conversations/{session_id}")
def read_conversation(
    session_id: str,
    limit: int = 100,
    before_id: str | None = None,
    current_user: dict = Depends(require_firebase_user),
):
    try:
        return store.get_conversation_page(
            session_id,
            current_user["uid"],
            limit,
            before_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


class FirebaseProfileRequest(BaseModel):
    profile: dict = Field(default_factory=dict)


class FirebaseStateRequest(BaseModel):
    state: dict = Field(default_factory=dict)


class FirebaseEventRequest(BaseModel):
    event_type: str = Field(min_length=1, max_length=100)
    payload: dict = Field(default_factory=dict)


def require_own_firebase_uid(user_id: str, current_user: dict) -> str:
    authenticated_uid = current_user["uid"]
    if user_id != authenticated_uid:
        raise HTTPException(
            status_code=403,
            detail="You cannot access another user's data.",
        )
    return authenticated_uid


@app.get("/v1/firebase/status", dependencies=[Depends(require_api_key)])
def firebase_health():
    return firebase_store.firebase_status()


@app.put("/v1/firebase/users/{user_id}")
def put_firebase_profile(
    user_id: str,
    request: FirebaseProfileRequest,
    current_user: dict = Depends(require_firebase_user),
):
    uid = require_own_firebase_uid(user_id, current_user)
    try:
        firebase_store.save_user_profile(uid, request.profile)
        return {"ok": True, "user_id": uid}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/v1/firebase/users/{user_id}")
def read_firebase_profile(
    user_id: str,
    current_user: dict = Depends(require_firebase_user),
):
    uid = require_own_firebase_uid(user_id, current_user)
    try:
        return {
            "user_id": uid,
            "profile": firebase_store.get_user_profile(uid),
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.put("/v1/firebase/agent-state/{user_id}")
def put_firebase_state(
    user_id: str,
    request: FirebaseStateRequest,
    current_user: dict = Depends(require_firebase_user),
):
    uid = require_own_firebase_uid(user_id, current_user)
    try:
        firebase_store.save_agent_state(uid, request.state)
        return {"ok": True, "user_id": uid}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/v1/firebase/agent-state/{user_id}")
def read_firebase_state(
    user_id: str,
    current_user: dict = Depends(require_firebase_user),
):
    uid = require_own_firebase_uid(user_id, current_user)
    try:
        return {
            "user_id": uid,
            "agent_state": firebase_store.get_agent_state(uid),
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/v1/firebase/events")
def create_firebase_event(
    request: FirebaseEventRequest,
    current_user: dict = Depends(require_firebase_user),
):
    try:
        event_id = firebase_store.publish_event(
            current_user["uid"], request.event_type, request.payload
        )
        return {"ok": True, "event_id": event_id}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/v1/firebase/events/{user_id}")
def read_firebase_events(
    user_id: str,
    limit: int = 50,
    current_user: dict = Depends(require_firebase_user),
):
    uid = require_own_firebase_uid(user_id, current_user)
    try:
        return {"items": firebase_store.list_events(uid, limit)}
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


class NodeRegisterRequest(BaseModel):
    node_id: str = Field(min_length=1, max_length=128)
    base_url: str = Field(default="", max_length=500)
    capabilities: list[str] = Field(default_factory=list)

class NodeHeartbeatRequest(BaseModel):
    metrics: dict = Field(default_factory=dict)

class DistributedTaskRequest(BaseModel):
    task_type: str = Field(min_length=1, max_length=64)
    payload: dict = Field(default_factory=dict)

class TaskLeaseRenewRequest(BaseModel):
    lease_id: str = Field(min_length=1, max_length=128)


class DistributedTaskResultRequest(BaseModel):
    lease_id: str = Field(min_length=1, max_length=128)
    result: dict = Field(default_factory=dict)


@app.post("/v1/nodes/register", dependencies=[Depends(require_api_key)])
def register_node(request: NodeRegisterRequest):
    try:
        return _registry_call(
            registry.provision_node,
            request.node_id,
            request.base_url,
            request.capabilities,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/nodes/{node_id}/heartbeat")
def heartbeat_node(
    node_id: str,
    request: NodeHeartbeatRequest,
    authenticated_node: str = Depends(require_node_auth),
):
    try:
        node = _registry_call(
            registry.heartbeat,
            authenticated_node,
            request.metrics,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if node is None:
        raise HTTPException(status_code=404, detail="Node is not registered.")

    return {"ok": True, "node": node}


@app.post("/v1/nodes/{node_id}/claim")
def claim_distributed_task(
    node_id: str,
    authenticated_node: str = Depends(require_node_auth),
):
    lease_seconds = registry.DEFAULT_TASK_LEASE_SECONDS
    task = _registry_call(
        registry.claim_task,
        authenticated_node,
        lease_seconds=lease_seconds,
    )

    return {
        "task": task,
        "lease_seconds": lease_seconds,
    }


@app.get("/v1/nodes", dependencies=[Depends(require_api_key)])
def nodes_list():
    return {"nodes": _registry_call(registry.list_nodes)}


@app.post("/v1/tasks", dependencies=[Depends(require_api_key)])
def create_distributed_task(request: DistributedTaskRequest):
    try:
        return _registry_call(
            registry.enqueue_task,
            request.task_type,
            request.payload,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/v1/nodes/{node_id}/tasks/{task_id}/lease")
def renew_distributed_task_lease(
    node_id: str,
    task_id: str,
    request: TaskLeaseRenewRequest,
    authenticated_node: str = Depends(require_node_auth),
):
    task = _registry_call(
        registry.renew_task_lease,
        task_id,
        authenticated_node,
        request.lease_id,
    )

    if task is None:
        raise HTTPException(
            status_code=404,
            detail="Task not found, lease expired, or not owned by this node.",
        )

    return {"ok": True, "task": task}


@app.post("/v1/nodes/{node_id}/tasks/{task_id}/result")
def submit_distributed_result(
    node_id: str,
    task_id: str,
    request: DistributedTaskResultRequest,
    authenticated_node: str = Depends(require_node_auth),
):
    try:
        task = _registry_call(
            registry.finish_task,
            task_id,
            authenticated_node,
            request.lease_id,
            request.result,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if task is None:
        raise HTTPException(
            status_code=404,
            detail="Task not found or not owned by this node.",
        )

    return {"ok": True, "task": task}


@app.get("/v1/tasks/{task_id}", dependencies=[Depends(require_api_key)])
def read_distributed_task(task_id: str):
    task = _registry_call(registry.get_task, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    return task
