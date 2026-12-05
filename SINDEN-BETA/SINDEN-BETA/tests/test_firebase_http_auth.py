from fastapi.testclient import TestClient

from sinden_beta import api


def test_firebase_http_authentication(monkeypatch):
    def fake_verify(token):
        if token == "valid-test-token":
            return {"uid": "user-A"}
        raise PermissionError("Invalid token")

    monkeypatch.setattr(
        api.firebase_store,
        "verify_firebase_id_token",
        fake_verify,
    )
    monkeypatch.setattr(
        api.firebase_store,
        "get_user_profile",
        lambda uid: {"name": "Test User"} if uid == "user-A" else None,
    )

    client = TestClient(api.app)

    missing = client.get("/v1/firebase/users/user-A")
    assert missing.status_code == 401

    invalid = client.get(
        "/v1/firebase/users/user-A",
        headers={"Authorization": "Bearer invalid-token"},
    )
    assert invalid.status_code == 401

    valid = client.get(
        "/v1/firebase/users/user-A",
        headers={"Authorization": "Bearer valid-test-token"},
    )
    assert valid.status_code == 200
    assert valid.json()["profile"]["name"] == "Test User"

    forbidden = client.get(
        "/v1/firebase/users/user-B",
        headers={"Authorization": "Bearer valid-test-token"},
    )
    assert forbidden.status_code == 403
