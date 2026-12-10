import pytest

from sinden.runtime import CancellationToken, ExecutionCancelled


def test_cancellation_starts_inactive():
    token = CancellationToken()

    assert token.cancelled is False
    assert token.reason is None


def test_cancel_sets_reason_and_state():
    token = CancellationToken()

    assert token.cancel("user requested") is True
    assert token.cancelled is True
    assert token.reason == "user requested"


def test_cancellation_is_one_way():
    token = CancellationToken()

    assert token.cancel("first") is True
    assert token.cancel("second") is False
    assert token.reason == "first"


def test_cancelled_token_raises():
    token = CancellationToken()
    token.cancel("shutdown")

    with pytest.raises(ExecutionCancelled, match="shutdown"):
        token.raise_if_cancelled()


def test_wait_returns_immediately_after_cancel():
    token = CancellationToken()
    token.cancel()

    assert token.wait(timeout=0) is True


def test_invalid_cancel_reason_rejected():
    token = CancellationToken()

    with pytest.raises(TypeError):
        token.cancel(123)


def test_negative_wait_timeout_rejected():
    token = CancellationToken()

    with pytest.raises(ValueError):
        token.wait(timeout=-1)
