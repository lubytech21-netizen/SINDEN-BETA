import pytest

from sinden.kernel.state import InvalidTransition, TaskState, TaskStatus


def test_task_lifecycle_reaches_success():
    task = TaskState("  test goal  ")
    assert task.goal == "test goal"
    task.transition(TaskStatus.READY)
    task.transition(TaskStatus.RUNNING)
    task.advance_step()
    task.transition(TaskStatus.SUCCEEDED, output="done")
    assert task.status == TaskStatus.SUCCEEDED
    assert task.output == "done"
    assert task.current_step == 1
    assert task.is_terminal


def test_terminal_state_rejects_transition():
    task = TaskState("test")
    task.transition(TaskStatus.CANCELLED)
    with pytest.raises(InvalidTransition):
        task.transition(TaskStatus.READY)


def test_empty_goal_is_rejected():
    with pytest.raises(ValueError):
        TaskState("   ")
