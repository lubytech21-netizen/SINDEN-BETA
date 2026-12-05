from fastapi.testclient import TestClient

from sinden_beta import api


def test_context_prepare_uses_authenticated_uid(monkeypatch):
    captured = {}

    class FakeBuilder:
        def build(self, **kwargs):
            captured.update(kwargs)
            return {
                "messages": [{"role": "system", "content": "test"}],
                "memory_count": 2,
                "history_count": 3,
                "prepared_count": 1,
                "context_usage": 100,
                "history_has_more": False,
                "history_cursor": None,
            }

    monkeypatch.setattr(api, "memory_context_builder", FakeBuilder())
    monkeypatch.setitem(
        api.app.dependency_overrides,
        api.require_firebase_user,
        lambda: {"uid": "user-A"},
    )

    client = TestClient(api.app)
    response = client.post(
        "/v1/context/prepare",
        json={
            "session_id": "session-1",
            "query": "test memory",
            "context_limit": 4096,
            "reserved_tokens": 512,
        },
    )

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert captured["user_id"] == "user-A"
    assert captured["session_id"] == "session-1"
    assert captured["query"] == "test memory"
    assert captured["context_limit"] == 4096


def test_context_prepare_rejects_missing_authentication():
    client = TestClient(api.app)

    response = client.post(
        "/v1/context/prepare",
        json={
            "session_id": "session-1",
            "query": "test memory",
        },
    )

    assert response.status_code == 401
