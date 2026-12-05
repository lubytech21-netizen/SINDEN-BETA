from datetime import datetime, timedelta, timezone

import pytest

from sinden_beta.agent.authority import OwnerAuthority


def test_owner_can_grant_and_revoke():
    authority = OwnerAuthority("owner")

    grant = authority.grant(
        "owner",
        "workspace_execute",
        "project",
        datetime.now(timezone.utc) + timedelta(hours=1),
    )

    assert authority.authorize("workspace_execute", "project")
    assert authority.revoke("owner", grant.grant_id)
    assert not authority.authorize("workspace_execute", "project")


def test_non_owner_cannot_grant():
    authority = OwnerAuthority("owner")

    with pytest.raises(PermissionError):
        authority.grant(
            "worker",
            "workspace_execute",
            "project",
            datetime.now(timezone.utc) + timedelta(hours=1),
        )


def test_expired_grant_is_rejected():
    authority = OwnerAuthority("owner")

    with pytest.raises(ValueError):
        authority.grant(
            "owner",
            "workspace_execute",
            "project",
            datetime.now(timezone.utc) - timedelta(seconds=1),
        )
