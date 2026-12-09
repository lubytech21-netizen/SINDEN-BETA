import pytest

from sinden.agent.orchestration.identity import ExecutionIdentity
from sinden.agent.orchestration.journal import (
    ExecutionJournal,
    ExecutionState,
    InvalidExecutionTransition,
)
from sinden.agent.orchestration.lifecycle import ExecutionJournalLifecycle


def make_claimed_execution(tmp_path):
    journal = ExecutionJournal(str(tmp_path / "lifecycle.db"))
    identity = ExecutionIdentity(
        trace_id="trace-lifecycle",
        iteration=0,
        call_index=0,
        call_id="call-lifecycle",
        tool_name="workspace_read",
        args_hash="a" * 64,
    )

    record, created = journal.claim_once(identity)
    assert created is True
    assert record.state is ExecutionState.CLAIMED

    record, acquired = journal.acquire_execution_lease(
        identity,
        "lifecycle-test-owner",
        ttl_seconds=60,
    )
    assert acquired is True

    lifecycle = ExecutionJournalLifecycle(
        journal,
        identity,
        owner="lifecycle-test-owner",
        fence_token=record.fence_token,
    )
    return journal, identity, lifecycle


def test_lifecycle_tracks_successful_execution(tmp_path):
    journal, identity, lifecycle = make_claimed_execution(tmp_path)

    try:
        assert lifecycle.mark_authorized().state is (
            ExecutionState.AUTHORIZED_INTENT
        )

        dispatched = lifecycle.mark_dispatched()
        assert dispatched.state is ExecutionState.DISPATCHED
        assert dispatched.side_effect_possible is True

        executing = lifecycle.mark_executing()
        assert executing.state is ExecutionState.EXECUTING
        assert executing.started_at is not None

        completed = lifecycle.mark_completed({"ok": True})
        assert completed.state is ExecutionState.COMPLETED
        assert completed.result == {"ok": True}
        assert completed.completed_at is not None
        assert completed.lease_owner is None
    finally:
        journal.close()


def test_lifecycle_can_deny_before_dispatch(tmp_path):
    journal, identity, lifecycle = make_claimed_execution(tmp_path)

    try:
        denied = lifecycle.mark_denied("security policy denied")
        assert denied.state is ExecutionState.DENIED
        assert denied.side_effect_possible is False
        assert denied.completed_at is not None
        assert denied.lease_owner is None
    finally:
        journal.close()


def test_lifecycle_can_deny_after_authorization_before_dispatch(tmp_path):
    journal, identity, lifecycle = make_claimed_execution(tmp_path)

    try:
        lifecycle.mark_authorized()
        denied = lifecycle.mark_denied("execution payload unavailable")

        assert denied.state is ExecutionState.DENIED
        assert denied.side_effect_possible is False
    finally:
        journal.close()


def test_lifecycle_marks_handler_failure_as_uncertain(tmp_path):
    journal, identity, lifecycle = make_claimed_execution(tmp_path)

    try:
        lifecycle.mark_authorized()
        lifecycle.mark_dispatched()
        lifecycle.mark_executing()

        uncertain = lifecycle.mark_uncertain("RuntimeError: handler failed")

        assert uncertain.state is ExecutionState.OUTCOME_UNKNOWN
        assert uncertain.side_effect_possible is True
        assert uncertain.note == "RuntimeError: handler failed"
        assert uncertain.lease_owner is None
    finally:
        journal.close()


def test_lifecycle_rejects_invalid_transition_order(tmp_path):
    journal, identity, lifecycle = make_claimed_execution(tmp_path)

    try:
        with pytest.raises(InvalidExecutionTransition):
            lifecycle.mark_executing()
    finally:
        journal.close()


def test_lifecycle_rejects_wrong_owner_or_fence(tmp_path):
    journal, identity, lifecycle = make_claimed_execution(tmp_path)

    try:
        with pytest.raises(InvalidExecutionTransition):
            ExecutionJournalLifecycle(
                journal,
                identity,
                owner="another-worker",
                fence_token=1,
            )
    finally:
        journal.close()


def test_lifecycle_rejects_boolean_fence_token(tmp_path):
    journal, identity, lifecycle = make_claimed_execution(tmp_path)

    try:
        with pytest.raises(ValueError):
            ExecutionJournalLifecycle(
                journal,
                identity,
                owner="lifecycle-test-owner",
                fence_token=True,
            )
    finally:
        journal.close()


def test_journal_adapter_implements_tool_lifecycle_protocol(tmp_path):
    from sinden.tools import ToolExecutionLifecycle

    journal, identity, lifecycle = make_claimed_execution(tmp_path)

    try:
        assert isinstance(lifecycle, ToolExecutionLifecycle)
    finally:
        journal.close()
