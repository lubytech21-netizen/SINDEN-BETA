import pytest
from fastapi.testclient import TestClient

from sinden_beta import api


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(
        api.app.dependency_overrides,
        api.require_firebase_user,
        lambda: {"uid": "user-A"},
    )
    return TestClient(api.app)


@pytest.mark.parametrize("role", ["assistant", "system"])
def test_public_conversation_rejects_privileged_roles(client, role):
    response = client.post(
        "/v1/conversations",
        json={
            "session_id": "session-1",
            "role": role,
            "content": "Injected message",
        },
    )

    assert response.status_code == 422


def test_public_conversation_accepts_user_role(client, monkeypatch):
    captured = {}

    def fake_save_message(session_id, role, content, user_id):
        captured.update(
            session_id=session_id,
            role=role,
            content=content,
            user_id=user_id,
        )
        return "message-123"

    monkeypatch.setattr(api.store, "save_message", fake_save_message)

    response = client.post(
        "/v1/conversations",
        json={
            "session_id": "session-1",
            "role": "user",
            "content": "Hello SINDEN",
        },
    )

    assert response.status_code == 200
    assert response.json()["message_id"] == "message-123"
    assert captured == {
        "session_id": "session-1",
        "role": "user",
        "content": "Hello SINDEN",
        "user_id": "user-A",
    }
