import pytest
from fastapi import HTTPException

from sinden_beta.api import require_api_key


def test_api_rejects_missing_configuration(monkeypatch):
    monkeypatch.delenv("SINDEN_API_KEY", raising=False)

    with pytest.raises(HTTPException) as exc:
        require_api_key("anything")

    assert exc.value.status_code == 503


def test_api_rejects_wrong_key(monkeypatch):
    monkeypatch.setenv("SINDEN_API_KEY", "correct-secret")

    with pytest.raises(HTTPException) as exc:
        require_api_key("wrong-secret")

    assert exc.value.status_code == 401


def test_api_accepts_correct_key(monkeypatch):
    monkeypatch.setenv("SINDEN_API_KEY", "correct-secret")

    assert require_api_key("correct-secret") is True
