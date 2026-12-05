import json
import os
from datetime import datetime, timezone
from typing import Any

import firebase_admin
from firebase_admin import auth, credentials, firestore

_app = None
_db = None
_init_error: str | None = None

def initialize_firebase() -> bool:
    """Initialize Firebase Admin using ADC or a service-account JSON secret."""
    global _app, _db, _init_error
    if _db is not None:
        return True

    try:
        if firebase_admin._apps:
            _app = firebase_admin.get_app()
        else:
            service_json = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
            project_id = os.getenv("FIREBASE_PROJECT_ID", "").strip() or None

            if service_json:
                info = json.loads(service_json)
                cred = credentials.Certificate(info)
                _app = firebase_admin.initialize_app(
                    cred, {"projectId": project_id or info.get("project_id")}
                )
            else:
                # Supports Application Default Credentials on supported hosts.
                options = {"projectId": project_id} if project_id else None
                _app = firebase_admin.initialize_app(options=options)

        _db = firestore.client(_app)
        _db.collection("_sinden_health").document("connection").set(
            {"service": "SINDEN-BETA", "checked_at": datetime.now(timezone.utc)},
            merge=True
        )
        _init_error = None
        return True
    except Exception as exc:
        _init_error = str(exc)
        _app = None
        _db = None
        return False

def firebase_status() -> dict[str, Any]:
    if _db is None:
        return {
            "configured": bool(
                os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON")
                or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
                or os.getenv("FIREBASE_PROJECT_ID")
            ),
            "connected": False,
            "error": _init_error
        }
    try:
        _db.collection("_sinden_health").document("connection").get()
        return {
            "configured": True,
            "connected": True,
            "project_id": os.getenv("FIREBASE_PROJECT_ID") or getattr(_app, "project_id", None)
        }
    except Exception as exc:
        return {"configured": True, "connected": False, "error": str(exc)}

def _database():
    if _db is None:
        raise RuntimeError(
            "Firebase is not initialized. Configure Firebase credentials and restart the API."
        )
    return _db

def save_user_profile(user_id: str, profile: dict):
    payload = {
        "profile": profile,
        "updated_at": datetime.now(timezone.utc)
    }
    _database().collection("sinden_users").document(user_id).set(payload, merge=True)
    return user_id

def get_user_profile(user_id: str):
    snap = _database().collection("sinden_users").document(user_id).get()
    return snap.to_dict() if snap.exists else None

def save_agent_state(user_id: str, state: dict):
    payload = {
        "state": state,
        "updated_at": datetime.now(timezone.utc)
    }
    _database().collection("sinden_agent_states").document(user_id).set(payload, merge=True)
    return user_id

def get_agent_state(user_id: str):
    snap = _database().collection("sinden_agent_states").document(user_id).get()
    return snap.to_dict() if snap.exists else None

def publish_event(user_id: str, event_type: str, payload: dict):
    event = {
        "user_id": user_id,
        "type": event_type,
        "payload": payload,
        "created_at": datetime.now(timezone.utc)
    }
    ref = _database().collection("sinden_events").add(event)
    return ref[1].id

def list_events(user_id: str, limit: int = 50):
    limit = max(1, min(limit, 200))
    docs = (
        _database().collection("sinden_events")
        .where("user_id", "==", user_id)
        .order_by("created_at", direction=firestore.Query.DESCENDING)
        .limit(limit).stream()
    )
    result = []
    for doc in docs:
        item = doc.to_dict()
        created = item.get("created_at")
        result.append({
            "id": doc.id,
            "user_id": item.get("user_id"),
            "type": item.get("type"),
            "payload": item.get("payload", {}),
            "created_at": created.isoformat() if created else None
        })
    return result



def verify_firebase_id_token(id_token: str) -> dict[str, Any]:
    """Verify a Firebase ID token and return its trusted claims."""
    if not id_token or not id_token.strip():
        raise ValueError("Firebase ID token is required.")

    if _app is None and not initialize_firebase():
        raise RuntimeError("Firebase Authentication is unavailable.")

    try:
        return auth.verify_id_token(
            id_token,
            app=_app,
            check_revoked=True,
        )
    except Exception as exc:
        raise PermissionError("Invalid or expired Firebase ID token.") from exc
