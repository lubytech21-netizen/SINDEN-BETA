from dataclasses import FrozenInstanceError

import pytest

from sinden.runtime import (
    CancellationToken,
    Deadline,
    DeadlineExceeded,
    ExecutionCancelled,
    ExecutionContext,
)
from sinden.security.scope import ExecutionScope


def make_context(**overrides):
    values = {
        "trace_id": "trace-001",
        "requester_id": "trusted-user",
        "scope": ExecutionScope(name="project"),
        "deadline": Deadline.after(30),
    }
    values.update(overrides)
    return ExecutionContext(**values)


def test_context_creation():
    context = make_context()

    assert context.trace_id == "trace-001"
    assert context.requester_id == "trusted-user"
    assert context.task_id is None
    assert context.remaining_seconds() > 0


def test_context_identity_is_immutable():
    context = make_context()

    with pytest.raises(FrozenInstanceError):
        context.trace_id = "other"


def test_context_binds_task_id_once():
    context = make_context()

    bound = context.with_task_id("task-001")

    assert bound.task_id == "task-001"
    assert bound.trace_id == context.trace_id
    assert bound.deadline is context.deadline
    assert bound.cancellation is context.cancellation


def test_context_allows_idempotent_task_binding():
    context = make_context().with_task_id("task-001")

    assert context.with_task_id("task-001") is context


def test_context_rejects_task_rebinding():
    context = make_context().with_task_id("task-001")

    with pytest.raises(ValueError):
        context.with_task_id("task-002")


def test_context_requires_trusted_requester():
    with pytest.raises(ValueError):
        make_context(requester_id=" ")


def test_context_requires_execution_scope():
    with pytest.raises(TypeError):
        make_context(scope="project")


def test_context_requires_deadline():
    with pytest.raises(TypeError):
        make_context(deadline=30)


def test_context_rejects_invalid_limits():
    with pytest.raises(ValueError):
        make_context(max_steps=0)

    with pytest.raises(ValueError):
        make_context(max_tokens=-1)

    with pytest.raises(ValueError):
        make_context(max_steps=True)


def test_context_cancellation_is_shared():
    token = CancellationToken()
    context = make_context(cancellation=token)

    token.cancel("operator request")

    with pytest.raises(ExecutionCancelled):
        context.check_active()


def test_context_deadline_is_enforced():
    context = make_context(deadline=Deadline(expires_at=0.000001))

    with pytest.raises(DeadlineExceeded):
        context.check_active()
