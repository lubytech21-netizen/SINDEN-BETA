import os
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv
from pymongo import ASCENDING, DESCENDING, MongoClient
from bson import ObjectId
from pymongo.errors import PyMongoError

load_dotenv()

_client: MongoClient | None = None
_db = None

def connect_mongodb():
    """Connect lazily and replace the active client only after validation."""
    global _client, _db

    uri = os.getenv("MONGODB_URI", "").strip()
    if not uri:
        return False

    database_name = os.getenv("MONGODB_DATABASE", "sinden_beta").strip()
    if not database_name:
        raise ValueError("MONGODB_DATABASE cannot be empty.")

    candidate = None

    try:
        candidate = MongoClient(
            uri,
            serverSelectionTimeoutMS=5000,
            connectTimeoutMS=5000,
            appname="SINDEN-BETA",
        )

        candidate.admin.command("ping")
        candidate_db = candidate[database_name]

        candidate_db.memories.create_index([
            ("user_id", ASCENDING),
            ("created_at", DESCENDING),
        ])
        candidate_db.conversations.create_index([
            ("session_id", ASCENDING),
            ("user_id", ASCENDING),
            ("created_at", ASCENDING),
        ])
        candidate_db.conversations.create_index([
            ("session_id", ASCENDING),
            ("user_id", ASCENDING),
            ("created_at", DESCENDING),
            ("_id", DESCENDING),
        ])
        candidate_db.agent_states.create_index([
            ("user_id", ASCENDING),
            ("updated_at", DESCENDING),
        ])

    except Exception:
        if candidate is not None:
            try:
                candidate.close()
            except Exception:
                pass
        raise

    old_client = _client

    # Commit the new connection only after ping and all indexes succeed.
    _client = candidate
    _db = candidate_db

    # Failure to close the old client must not invalidate the new connection.
    if old_client is not None and old_client is not candidate:
        try:
            old_client.close()
        except Exception:
            import logging
            logging.getLogger(__name__).exception(
                "Failed to close replaced MongoDB client."
            )

    return True

def mongodb_status() -> dict[str, Any]:
    if _client is None or _db is None:
        return {"configured": bool(os.getenv("MONGODB_URI")), "connected": False}
    try:
        _client.admin.command("ping")
        return {"configured": True, "connected": True, "database": _db.name}
    except PyMongoError as exc:
        return {"configured": True, "connected": False, "error": str(exc)}

def _database():
    if _db is None:
        raise RuntimeError("MongoDB is not connected. Set MONGODB_URI and restart SINDEN-BETA.")
    return _db

def save_memory(user_id: str, content: str, kind: str = "note", metadata: dict | None = None):
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("Memory owner UID is required.")

    doc = {
        "user_id": user_id,
        "content": content,
        "kind": kind,
        "metadata": metadata or {},
        "created_at": datetime.now(timezone.utc)
    }
    result = _database().memories.insert_one(doc)
    return str(result.inserted_id)

def get_memories(user_id: str, limit: int = 50):
    limit = max(1, min(limit, 200))
    docs = _database().memories.find(
        {"user_id": user_id},
        {"user_id": 1, "content": 1, "kind": 1, "metadata": 1, "created_at": 1}
    ).sort("created_at", DESCENDING).limit(limit)
    return [
        {
            "id": str(doc["_id"]),
            "content": doc["content"],
            "kind": doc.get("kind", "note"),
            "metadata": doc.get("metadata", {}),
            "created_at": doc["created_at"].isoformat()
        }
        for doc in docs
    ]


def search_memories(user_id: str, query: str, limit: int = 20):
    """Search a user's memories using case-insensitive text matching."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("Memory owner UID is required.")

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Memory search query is required.")

    terms = list(dict.fromkeys(
        term.casefold()
        for term in query.split()
        if term.strip()
    ))

    if not terms:
        raise ValueError("Memory search query is required.")

    limit = max(1, min(limit, 100))

    docs = _database().memories.find(
        {"user_id": user_id},
        {
            "user_id": 1,
            "content": 1,
            "kind": 1,
            "metadata": 1,
            "created_at": 1,
        },
    )

    results = []

    for doc in docs:
        content = str(doc.get("content", ""))
        normalized = content.casefold()

        matched = [
            term for term in terms
            if term in normalized
        ]

        if not matched:
            continue

        score = sum(normalized.count(term) for term in matched)
        results.append({
            "id": str(doc["_id"]),
            "content": content,
            "kind": doc.get("kind", "note"),
            "metadata": doc.get("metadata", {}),
            "created_at": doc["created_at"].isoformat(),
            "relevance": score,
        })

    results.sort(
        key=lambda item: (
            item["relevance"],
            item["created_at"],
        ),
        reverse=True,
    )

    return results[:limit]


def save_message(
    session_id: str,
    role: str,
    content: str,
    user_id: str,
):
    if not user_id:
        raise ValueError("Conversation owner UID is required.")

    doc = {
        "session_id": session_id,
        "user_id": user_id,
        "role": role,
        "content": content,
        "created_at": datetime.now(timezone.utc)
    }
    result = _database().conversations.insert_one(doc)
    return str(result.inserted_id)


def get_conversation(
    session_id: str,
    user_id: str,
    limit: int = 100,
):
    if not user_id:
        raise ValueError("Conversation owner UID is required.")

    limit = max(1, min(limit, 500))
    docs = _database().conversations.find(
        {
            "session_id": session_id,
            "user_id": user_id,
        }
    ).sort("created_at", ASCENDING).limit(limit)

    return [
        {
            "id": str(doc["_id"]),
            "role": doc["role"],
            "content": doc["content"],
            "created_at": doc["created_at"].isoformat()
        }
        for doc in docs
    ]


def get_conversation_page(
    session_id: str,
    user_id: str,
    limit: int = 100,
    before_id: str | None = None,
):
    """Retrieve a chronological conversation page using an ObjectId cursor."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("Conversation owner UID is required.")

    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("Conversation session ID is required.")

    limit = max(1, min(limit, 500))
    base_query = {
        "session_id": session_id,
        "user_id": user_id,
    }
    query = dict(base_query)

    if before_id is not None:
        if not ObjectId.is_valid(before_id):
            raise ValueError("Invalid conversation cursor.")

        cursor_id = ObjectId(before_id)
        cursor_doc = _database().conversations.find_one({
            **base_query,
            "_id": cursor_id,
        })

        if cursor_doc is None:
            raise ValueError("Conversation cursor not found.")

        query["$or"] = [
            {"created_at": {"$lt": cursor_doc["created_at"]}},
            {
                "created_at": cursor_doc["created_at"],
                "_id": {"$lt": cursor_id},
            },
        ]

    docs = list(
        _database().conversations.find(query)
        .sort([("created_at", DESCENDING), ("_id", DESCENDING)])
        .limit(limit + 1)
    )

    has_more = len(docs) > limit
    docs = docs[:limit]
    docs.reverse()

    items = [
        {
            "id": str(doc["_id"]),
            "role": doc["role"],
            "content": doc["content"],
            "created_at": doc["created_at"].isoformat(),
        }
        for doc in docs
    ]

    return {
        "items": items,
        "has_more": has_more,
        "next_cursor": items[0]["id"] if has_more and items else None,
    }


def save_agent_state(user_id: str, state: dict):
    doc = {
        "user_id": user_id,
        "state": state,
        "updated_at": datetime.now(timezone.utc)
    }
    _database().agent_states.update_one(
        {"user_id": user_id},
        {"$set": doc},
        upsert=True
    )

def get_agent_state(user_id: str):
    doc = _database().agent_states.find_one({"user_id": user_id})
    if not doc:
        return None
    return {
        "state": doc.get("state", {}),
        "updated_at": doc["updated_at"].isoformat()
    }

def close_mongodb():
    """Clear active references before closing the underlying client."""
    global _client, _db

    client = _client
    _client = None
    _db = None

    if client is not None:
        client.close()
