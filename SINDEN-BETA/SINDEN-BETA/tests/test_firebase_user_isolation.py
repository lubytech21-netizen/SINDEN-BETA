import pytest
from fastapi import HTTPException
from sinden_beta.api import require_own_firebase_uid


def test_user_can_access_own_data():
    result = require_own_firebase_uid(
        "user-A",
        {"uid": "user-A"},
    )
    assert result == "user-A"


def test_user_cannot_access_another_users_data():
    with pytest.raises(HTTPException) as exc:
        require_own_firebase_uid(
            "user-B",
            {"uid": "user-A"},
        )

    assert exc.value.status_code == 403


def test_missing_authenticated_uid_is_rejected():
    with pytest.raises(KeyError):
        require_own_firebase_uid(
            "user-A",
            {},
        )
