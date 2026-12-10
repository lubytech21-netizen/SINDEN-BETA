import time

import pytest

from sinden.kernel import BudgetLimits, KernelLoop, StepResult, TaskStatus
from sinden.runtime import CancellationToken, Deadline, ExecutionContext
from sinden.security.scope import ExecutionScope


def make_context(*, deadline=None, cancellation=None):
    return ExecutionContext(
        trace_id="trace-kernel",
        requester_id="trusted-user",
        scope=ExecutionScope(name="project"),
        deadline=deadline or Deadline.after(30),
        cancellation=cancellation or CancellationToken(),
    )


def test_kernel_accepts_shared_execution_context():
    context = make_context()

    task = KernelLoop().run(
        "test task",
        lambda _: StepResult(done=True, output="ok"),
        execution_context=context,
    )

    assert task.status == TaskStatus.SUCCEEDED
    assert task.output == "ok"


def test_kernel_obeys_shared_cancellation_before_step():
    token = CancellationToken()
    token.cancel("cancelled by caller")
    context = make_context(cancellation=token)
    called = []

    task = KernelLoop().run(
        "test task",
        lambda _: called.append(True) or StepResult(done=True),
        execution_context=context,
    )

    assert task.status == TaskStatus.CANCELLED
    assert called == []


def test_kernel_obeys_shared_cancellation_after_step():
    token = CancellationToken()
    context = make_context(cancellation=token)

    def runner(_):
        token.cancel("cancelled during execution")
        return StepResult(done=True, output="intermediate")

    task = KernelLoop().run(
        "test task",
        runner,
        execution_context=context,
    )

    assert task.status == TaskStatus.CANCELLED


def test_kernel_uses_shared_deadline():
    context = make_context(
        deadline=Deadline(expires_at=time.monotonic() - 1)
    )

    task = KernelLoop().run(
        "test task",
        lambda _: StepResult(done=True),
        execution_context=context,
    )

    assert task.status == TaskStatus.FAILED
    assert "deadline" in task.error.lower()


def test_kernel_preserves_legacy_cancel_check():
    task = KernelLoop().run(
        "test task",
        lambda _: StepResult(done=True),
        cancel_check=lambda: True,
    )

    assert task.status == TaskStatus.CANCELLED


def test_kernel_preserves_legacy_budget_behavior():
    task = KernelLoop().run(
        "test task",
        lambda _: StepResult(done=False),
        budget_limits=BudgetLimits(max_steps=1),
    )

    assert task.status == TaskStatus.FAILED
    assert "Step budget exceeded" in task.error


def test_kernel_rejects_invalid_execution_context():
    with pytest.raises(TypeError):
        KernelLoop().run(
            "test task",
            lambda _: StepResult(done=True),
            execution_context="untrusted",
        )


def test_shared_deadline_is_not_reset_by_budget_tracker():
    from sinden.kernel.budget import BudgetTracker

    deadline = Deadline.after(30)
    tracker = BudgetTracker(deadline=deadline)

    assert tracker.deadline is deadline
    assert tracker.remaining_seconds() <= 30


def test_local_timeout_is_also_enforced_with_shared_deadline():
    from sinden.kernel.budget import BudgetTracker

    deadline = Deadline.after(30)
    tracker = BudgetTracker(
        BudgetLimits(timeout_seconds=0.01),
        deadline=deadline,
    )

    time.sleep(0.02)

    with pytest.raises(Exception, match="Time budget exceeded"):
        tracker.check_time()


def test_remaining_time_uses_the_earliest_deadline():
    from sinden.kernel.budget import BudgetTracker

    deadline = Deadline.after(30)
    tracker = BudgetTracker(
        BudgetLimits(timeout_seconds=10),
        deadline=deadline,
    )

    assert tracker.deadline is deadline
    assert tracker.remaining_seconds() <= 10


def test_kernel_binds_execution_context_to_generated_task_id():
    context = make_context()

    task = KernelLoop().run(
        "bind context",
        lambda _: StepResult(done=True, output="ok"),
        execution_context=context,
    )

    bound = task.execution_context
    assert bound is not None
    assert bound.task_id == task.task_id
    assert bound.trace_id == context.trace_id
    assert bound.requester_id == context.requester_id
    assert bound.session_id == context.session_id
    assert bound.deadline is context.deadline
    assert bound.cancellation is context.cancellation
    assert context.task_id is None


def test_task_rejects_rebinding_to_another_execution_context():
    from sinden.kernel.state import InvalidTransition, TaskState

    task = TaskState("binding test")
    first = make_context().with_task_id(task.task_id)
    second = make_context().with_task_id(task.task_id)

    task.bind_execution_context(first)
    task.bind_execution_context(first)

    with pytest.raises(InvalidTransition, match="already has"):
        task.bind_execution_context(second)


def test_task_rejects_context_bound_to_different_task():
    from sinden.kernel.state import TaskState

    task = TaskState("binding test")
    other = make_context().with_task_id("another-task-id")

    with pytest.raises(ValueError, match="must match"):
        task.bind_execution_context(other)


def test_kernel_rejects_context_already_bound_to_another_task():
    context = make_context().with_task_id("prebound-to-different-task")

    with pytest.raises(ValueError, match="already bound"):
        KernelLoop().run(
            "reject mismatched context",
            lambda _: StepResult(done=True),
            execution_context=context,
        )


def test_execution_context_accepts_internal_agent_id():
    context = ExecutionContext(
        trace_id="trace-agent",
        requester_id="trusted-user",
        scope=ExecutionScope(name="project"),
        deadline=Deadline.after(30),
        agent_id="sinden.primary",
    )

    assert context.agent_id == "sinden.primary"


def test_execution_context_keeps_agent_id_optional_for_legacy():
    context = make_context()

    assert context.agent_id is None


@pytest.mark.parametrize("agent_id", ["", " ", "\t", "\n"])
def test_execution_context_rejects_empty_agent_id(agent_id):
    with pytest.raises(ValueError, match="agent_id"):
        ExecutionContext(
            trace_id="trace-agent",
            requester_id="trusted-user",
            scope=ExecutionScope(name="project"),
            deadline=Deadline.after(30),
            agent_id=agent_id,
        )


def test_execution_context_rejects_non_string_agent_id():
    with pytest.raises(ValueError, match="agent_id"):
        ExecutionContext(
            trace_id="trace-agent",
            requester_id="trusted-user",
            scope=ExecutionScope(name="project"),
            deadline=Deadline.after(30),
            agent_id=123,
        )


def test_execution_context_preserves_agent_id_when_binding_task():
    context = ExecutionContext(
        trace_id="trace-agent",
        requester_id="trusted-user",
        scope=ExecutionScope(name="project"),
        deadline=Deadline.after(30),
        agent_id="sinden.research",
    )

    bound = context.with_task_id("task-agent-001")

    assert bound.agent_id == "sinden.research"
    assert bound.task_id == "task-agent-001"
    assert context.task_id is None
