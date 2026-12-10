from sinden.kernel import BudgetLimits, KernelLoop, StepResult, TaskStatus


def test_kernel_runs_without_model_provider():
    calls = []

    def runner(task):
        calls.append(task.current_step)
        return StepResult(done=task.current_step == 2, output="finished")

    task = KernelLoop().run("complete a deterministic task", runner)
    assert task.status == TaskStatus.SUCCEEDED
    assert task.output == "finished"
    assert calls == [1, 2]


def test_kernel_enforces_step_budget():
    task = KernelLoop().run(
        "never finish",
        lambda _: StepResult(done=False),
        budget_limits=BudgetLimits(max_steps=2),
    )
    assert task.status == TaskStatus.FAILED
    assert "Step budget exceeded" in task.error
    assert task.current_step == 2


def test_kernel_supports_cancellation():
    task = KernelLoop().run(
        "cancel me",
        lambda _: StepResult(done=False),
        cancel_check=lambda: True,
    )
    assert task.status == TaskStatus.CANCELLED
    assert task.current_step == 0


def test_kernel_rejects_invalid_runner_result():
    task = KernelLoop().run("bad runner", lambda _: "not a StepResult")
    assert task.status == TaskStatus.FAILED
    assert "StepResult" in task.error


def test_kernel_honors_explicit_terminal_statuses():
    for status in (
        TaskStatus.WAITING,
        TaskStatus.FAILED,
        TaskStatus.CANCELLED,
    ):
        task = KernelLoop().run(
            "explicit terminal status",
            lambda _: StepResult(
                done=True,
                output={"result": status.value},
                terminal_status=status,
            ),
        )

        assert task.status == status
        assert task.output == {"result": status.value}


def test_step_result_preserves_default_success_status():
    result = StepResult(done=True, output="legacy-compatible")

    assert result.terminal_status is None

    task = KernelLoop().run("legacy completion", lambda _: result)

    assert task.status == TaskStatus.SUCCEEDED
    assert task.output == "legacy-compatible"
