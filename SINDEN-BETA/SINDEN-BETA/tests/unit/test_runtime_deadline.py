import time

import pytest

from sinden.runtime import Deadline, DeadlineExceeded


def test_deadline_after_creates_future_deadline():
    deadline = Deadline.after(10)

    assert deadline.expires_at > time.monotonic()
    assert deadline.remaining() > 0
    assert deadline.expired is False


def test_expired_deadline_raises():
    deadline = Deadline(expires_at=time.monotonic() - 1)

    assert deadline.expired is True

    with pytest.raises(DeadlineExceeded):
        deadline.check()


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_invalid_timeout_rejected(timeout):
    with pytest.raises(ValueError):
        Deadline.after(timeout)


@pytest.mark.parametrize("timeout", [True, "10", None])
def test_invalid_timeout_type_rejected(timeout):
    with pytest.raises(TypeError):
        Deadline.after(timeout)


@pytest.mark.parametrize("expires_at", [True, "123", float("nan"), float("inf")])
def test_invalid_absolute_deadline_rejected(expires_at):
    with pytest.raises((TypeError, ValueError)):
        Deadline(expires_at=expires_at)
