from contextlib import asynccontextmanager
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Header, Depends
from pydantic import BaseModel, Field

from .config import SindenConfig, estimate_parameter_count
from .agent.planner import SindenPlanner
from .agent.context_factory import create_context_engine
from .agent.memory_context import MemoryContextBuilder
from . import store, firebase_store
from .distributed import registry

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "sinden_beta_546b.json"
config = SindenConfig.from_file(CONFIG_PATH)
planner = SindenPlanner()
context_engine = create_context_engine(CONFIG_PATH.parent / "context.yaml")
memory_context_builder = MemoryContextBuilder(store, context_engine)
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        try:
            store.connect_mongodb()
        except Exception as exc:
            print(f"[SINDEN-BETA] MongoDB connection unavailable: {exc}")

        if not firebase_store.initialize_firebase():
            print(
                "[SINDEN-BETA] Firebase unavailable: "
                f"{firebase_store.firebase_status().get('error')}"
            )

        yield
    finally:
        store.close_mongodb()


app = FastAPI(
    title="SINDEN-BETA API",
    version="0.2.0",
    lifespan=lifespan,
)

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
    role: str = Field(pattern="^(user|assistant|system)$")
    content: str = Field(min_length=1, max_length=12000)


class ContextPrepareRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=1, max_length=1000)
    context_limit: int = Field(default=8192, ge=1, le=200000)
    reserved_tokens: int = Field(default=1024, ge=0, le=100000)
    memory_limit: int = Field(default=10, ge=1, le=100)
    history_limit: int = Field(default=100, ge=1, le=500)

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
            context_limit=request.context_limit,
            reserved_tokens=request.reserved_tokens,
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

class DistributedTaskResultRequest(BaseModel):
    result: dict = Field(default_factory=dict)

@app.post("/v1/nodes/register", dependencies=[Depends(require_api_key)])
def register_node(request: NodeRegisterRequest):
    return registry.register_node(request.node_id, request.base_url, request.capabilities)

@app.post("/v1/nodes/{node_id}/heartbeat", dependencies=[Depends(require_api_key)])
def node_heartbeat(node_id: str, request: NodeHeartbeatRequest):
    node = registry.heartbeat(node_id, request.metrics)
    if node is None:
        raise HTTPException(status_code=404, detail="Node is not registered.")
    return {"ok": True, "node": node}

@app.get("/v1/nodes", dependencies=[Depends(require_api_key)])
def nodes_list():
    return {"nodes": registry.list_nodes()}

@app.post("/v1/tasks", dependencies=[Depends(require_api_key)])
def create_distributed_task(request: DistributedTaskRequest):
    try:
        return registry.enqueue_task(request.task_type, request.payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@app.post("/v1/nodes/{node_id}/claim", dependencies=[Depends(require_api_key)])
def claim_distributed_task(node_id: str):
    node = registry.heartbeat(node_id, {})
    if node is None:
        raise HTTPException(status_code=404, detail="Node is not registered.")
    return {"task": registry.claim_task(node_id)}

@app.post("/v1/nodes/{node_id}/tasks/{task_id}/result", dependencies=[Depends(require_api_key)])
def submit_distributed_result(node_id: str, task_id: str, request: DistributedTaskResultRequest):
    task = registry.finish_task(task_id, node_id, request.result)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found or not owned by this node.")
    return {"ok": True, "task": task}

@app.get("/v1/tasks/{task_id}", dependencies=[Depends(require_api_key)])
def read_distributed_task(task_id: str):
    task = registry.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    return task
