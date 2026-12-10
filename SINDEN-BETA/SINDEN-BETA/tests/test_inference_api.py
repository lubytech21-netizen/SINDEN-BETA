from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from sinden_beta import api


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("SINDEN_OWNER_ID", "owner-123")
    monkeypatch.setitem(
        api.app.dependency_overrides,
        api.require_firebase_user,
        lambda: {"uid": "owner-123"},
    )
    previous_runtime = getattr(api.app.state, "model_runtime", None)
    api.app.state.model_runtime = None

    test_client = TestClient(api.app)
    yield test_client

    api.app.state.model_runtime = previous_runtime
    api.app.dependency_overrides.pop(api.require_firebase_user, None)


def successful_result(text="SINDEN response"):
    return SimpleNamespace(
        succeeded=True,
        response=SimpleNamespace(
            text=text,
            provider="openai",
            model_id="gpt-4.1",
            tool_calls=(),
        ),
        token_usage=42,
    )


def install_fake_runtime(monkeypatch, run):
    fake_agent = SimpleNamespace(run=run)
    fake_runtime = SimpleNamespace(agent=fake_agent)
    monkeypatch.setattr(api.app.state, "model_runtime", fake_runtime, raising=False)


def test_owner_can_run_inference(client, monkeypatch):
    captured = {}

    def fake_run(prompt, **kwargs):
        captured["prompt"] = prompt
        captured.update(kwargs)
        return successful_result()

    install_fake_runtime(monkeypatch, fake_run)

    response = client.post(
        "/v1/inference",
        json={"session_id": "session-A", "prompt": "Hello SINDEN"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "SINDEN response"
    assert body["provider"] == "openai"
    assert body["model_id"] == "gpt-4.1"
    assert body["session_id"] == "session-A"
    assert body["status"] == "succeeded"
    assert captured["prompt"] == "Hello SINDEN"
    assert captured["max_tokens"] == 512
    assert captured["temperature"] == 0.7
    assert captured["session_id"] != "session-A"


def test_non_owner_is_forbidden(client, monkeypatch):
    monkeypatch.setitem(
        api.app.dependency_overrides,
        api.require_firebase_user,
        lambda: {"uid": "not-owner"},
    )

    response = client.post(
        "/v1/inference",
        json={"session_id": "session-A", "prompt": "Hello"},
    )

    assert response.status_code == 403


def test_missing_owner_configuration_fails_closed(client, monkeypatch):
    monkeypatch.delenv("SINDEN_OWNER_ID", raising=False)

    response = client.post(
        "/v1/inference",
        json={"session_id": "session-A", "prompt": "Hello"},
    )

    assert response.status_code == 503


@pytest.mark.parametrize(
    "extra_field",
    [
        {"uid": "owner-123"},
        {"provider": "other-provider"},
        {"model_id": "other-model"},
        {"tools": [{"name": "dangerous"}]},
    ],
)
def test_client_cannot_supply_identity_or_model_controls(
    client, extra_field
):
    payload = {
        "session_id": "session-A",
        "prompt": "Hello",
        **extra_field,
    }

    response = client.post("/v1/inference", json=payload)

    assert response.status_code == 422


def test_internal_session_namespace_isolated():
    first = api.derive_internal_session_id("owner-A", "session-1")
    same = api.derive_internal_session_id("owner-A", "session-1")
    other_user = api.derive_internal_session_id("owner-B", "session-1")
    other_session = api.derive_internal_session_id("owner-A", "session-2")

    assert first == same
    assert first != other_user
    assert first != other_session
    assert "owner-A" not in first
    assert "session-1" not in first


def test_inference_runtime_unavailable_returns_503(client):
    response = client.post(
        "/v1/inference",
        json={"session_id": "session-A", "prompt": "Hello"},
    )

    assert response.status_code == 503


def test_provider_failure_releases_limiter_slot(client, monkeypatch):
    def failing_run(*args, **kwargs):
        raise RuntimeError("provider failure")

    install_fake_runtime(monkeypatch, failing_run)

    response = client.post(
        "/v1/inference",
        json={"session_id": "session-A", "prompt": "Hello"},
    )

    assert response.status_code == 502
    assert api.inference_limiter._in_flight.get("owner-123", 0) == 0


def test_failed_agent_result_returns_502(client, monkeypatch):
    failed = SimpleNamespace(
        succeeded=False,
        response=None,
        token_usage=0,
    )
    install_fake_runtime(monkeypatch, lambda *a, **k: failed)

    response = client.post(
        "/v1/inference",
        json={"session_id": "session-A", "prompt": "Hello"},
    )

    assert response.status_code == 502
    assert api.inference_limiter._in_flight.get("owner-123", 0) == 0


def test_tool_calls_are_rejected_and_not_executed(client, monkeypatch):
    result = successful_result()
    result.response.tool_calls = (object(),)
    install_fake_runtime(monkeypatch, lambda *a, **k: result)

    response = client.post(
        "/v1/inference",
        json={"session_id": "session-A", "prompt": "Hello"},
    )

    assert response.status_code == 502
    assert api.inference_limiter._in_flight.get("owner-123", 0) == 0


def test_rate_limiter_enforces_window_and_concurrency():
    limiter = api.InferenceRateLimiter(limit=2, window_seconds=60)

    assert limiter.acquire("owner") is True
    assert limiter.acquire("owner") is False

    limiter.release("owner")
    assert limiter.acquire("owner") is True

    limiter.release("owner")
    assert limiter.acquire("owner") is False

    limiter.release("owner")
    assert limiter.acquire("owner") is False
