import pytest

from sinden.agent.orchestration.identity import ExecutionIdentity
from sinden.agent.orchestration.journal import (
    ExecutionIdentityConflict,
    ExecutionJournal,
    ExecutionState,
    InvalidExecutionTransition,
)
from sinden.llm.interface import ToolCall


@pytest.fixture
def journal(tmp_path):
    instance = ExecutionJournal(str(tmp_path / "execution.sqlite3"))
    yield instance
    instance.close()


def make_identity(
    *,
    trace_id="trace-1",
    iteration=0,
    call_index=0,
    call_id="call-1",
    arguments=None,
):
    call = ToolCall(
        id=call_id,
        name="workspace_write",
        arguments=arguments or {"path": "file.txt", "content": "hello"},
    )
    return ExecutionIdentity.from_tool_call(
        trace_id=trace_id,
        iteration=iteration,
        call_index=call_index,
        call=call,
    )



def _journal_transition(journal_obj, identity, target, **kwargs):
    """Test helper: transition using a real execution lease and fence."""
    owner = "test-execution-worker"
    record = journal_obj.get(identity)

    if record is not None and record.state is ExecutionState.CLAIMED:
        if record.lease_kind is None:
            record, acquired = journal_obj.acquire_execution_lease(
                identity, owner, ttl_seconds=30
            )
            assert acquired is True

    fence_token = record.fence_token if record is not None else 0

    return journal_obj.transition(
        identity,
        target,
        owner=owner,
        fence_token=fence_token,
        **kwargs,
    )


def test_claim_creates_initial_record(journal):
    identity = make_identity()

    record = journal.claim(identity)

    assert record.identity == identity
    assert record.state is ExecutionState.CLAIMED
    assert record.result is None


def test_claim_is_idempotent_for_same_identity(journal):
    identity = make_identity()

    first = journal.claim(identity)
    second = journal.claim(identity)

    assert first.identity == second.identity
    assert first.state is second.state is ExecutionState.CLAIMED


def test_claim_rejects_different_payload_at_same_position(journal):
    first = make_identity(arguments={"path": "a.txt"})
    second = make_identity(arguments={"path": "b.txt"})

    journal.claim(first)

    with pytest.raises(ExecutionIdentityConflict):
        journal.claim(second)


def test_claim_rejects_different_call_id_at_same_position(journal):
    first = make_identity(call_id="call-a")
    second = make_identity(call_id="call-b")

    journal.claim(first)

    with pytest.raises(ExecutionIdentityConflict):
        journal.claim(second)


def test_transition_follows_authorized_dispatch_execution(journal):
    identity = make_identity()
    journal.claim(identity)

    _journal_transition(journal, identity, ExecutionState.AUTHORIZED_INTENT)
    _journal_transition(journal, identity, ExecutionState.DISPATCHED)
    record = _journal_transition(journal, identity, ExecutionState.EXECUTING)

    assert record.state is ExecutionState.EXECUTING


def test_completed_result_is_persisted(journal):
    identity = make_identity()
    journal.claim(identity)
    _journal_transition(journal, identity, ExecutionState.AUTHORIZED_INTENT)
    _journal_transition(journal, identity, ExecutionState.DISPATCHED)
    _journal_transition(journal, identity, ExecutionState.EXECUTING)

    _journal_transition(journal,
        identity,
        ExecutionState.COMPLETED,
        result={"written": True, "bytes": 5},
    )

    record = journal.get(identity)
    assert record.state is ExecutionState.COMPLETED
    assert record.result == {"written": True, "bytes": 5}


def test_unknown_outcome_requires_reconciliation_lease(journal):
    identity = make_identity()
    _prepare_unknown_execution(
        journal, identity, note="Checking external resource state."
    )

    record, acquired = journal.acquire_reconciliation_lease(
        identity, "test-reconciler", ttl_seconds=30
    )

    assert acquired is True
    assert record.state is ExecutionState.RECONCILING
    assert record.note == "Checking external resource state."
    assert record.lease_owner == "test-reconciler"
    assert record.lease_kind == "reconciliation"
    assert record.fence_token == 2


@pytest.mark.parametrize(
    "target",
    [
        ExecutionState.DISPATCHED,
        ExecutionState.EXECUTING,
        ExecutionState.COMPLETED,
    ],
)
def test_claimed_cannot_skip_required_states(journal, target):
    identity = make_identity()
    journal.claim(identity)

    with pytest.raises(InvalidExecutionTransition):
        _journal_transition(journal, identity, target)


def test_terminal_state_cannot_be_reopened(journal):
    identity = make_identity()
    journal.claim(identity)
    _journal_transition(journal, identity, ExecutionState.DENIED)

    with pytest.raises(InvalidExecutionTransition):
        _journal_transition(journal, identity, ExecutionState.AUTHORIZED_INTENT)


def test_reconciliation_can_resolve_to_failed(journal):
    identity = make_identity()
    _prepare_unknown_execution(journal, identity)

    _, owner, fence_token = _acquire_reconciliation(journal, identity)
    record = journal.resolve_outcome_unknown(
        identity,
        ExecutionState.FAILED,
        owner=owner,
        fence_token=fence_token,
        result={"verified": False},
        note="External inspection confirmed no successful operation.",
    )

    assert record.state is ExecutionState.FAILED


def test_journal_rejects_non_json_result(journal):
    identity = make_identity()
    journal.claim(identity)
    _journal_transition(journal, identity, ExecutionState.AUTHORIZED_INTENT)
    _journal_transition(journal, identity, ExecutionState.DISPATCHED)
    _journal_transition(journal, identity, ExecutionState.EXECUTING)

    with pytest.raises(ValueError, match="JSON-compatible"):
        _journal_transition(journal,
            identity,
            ExecutionState.COMPLETED,
            result={"invalid": object()},
        )

    assert journal.get(identity).state is ExecutionState.EXECUTING


def test_get_returns_none_for_unknown_identity(journal):
    assert journal.get(make_identity()) is None


def test_journal_survives_reopen(tmp_path):
    path = str(tmp_path / "persistent.sqlite3")
    identity = make_identity()

    first = ExecutionJournal(path)
    first.claim(identity)
    _journal_transition(first, identity, ExecutionState.AUTHORIZED_INTENT)
    first.close()

    second = ExecutionJournal(path)
    try:
        record = second.get(identity)
        assert record.state is ExecutionState.AUTHORIZED_INTENT
    finally:
        second.close()


def test_dispatched_cannot_be_denied(journal):
    identity = make_identity()
    journal.claim(identity)
    _journal_transition(journal, identity, ExecutionState.AUTHORIZED_INTENT)
    _journal_transition(journal, identity, ExecutionState.DISPATCHED)

    with pytest.raises(InvalidExecutionTransition):
        _journal_transition(journal, identity, ExecutionState.DENIED)


def test_executing_cannot_be_marked_failed_without_reconciliation(journal):
    identity = make_identity()
    journal.claim(identity)
    _journal_transition(journal, identity, ExecutionState.AUTHORIZED_INTENT)
    _journal_transition(journal, identity, ExecutionState.DISPATCHED)
    _journal_transition(journal, identity, ExecutionState.EXECUTING)

    with pytest.raises(InvalidExecutionTransition):
        _journal_transition(journal, identity, ExecutionState.FAILED)

    assert journal.get(identity).state is ExecutionState.EXECUTING


def test_list_non_terminal_returns_only_pending_records(journal):
    states = [
        ExecutionState.CLAIMED,
        ExecutionState.AUTHORIZED_INTENT,
        ExecutionState.DISPATCHED,
        ExecutionState.EXECUTING,
        ExecutionState.OUTCOME_UNKNOWN,
        ExecutionState.RECONCILING,
    ]

    identities = []
    for index, state in enumerate(states):
        identity = make_identity(
            trace_id=f"trace-{index}",
            call_index=index,
            call_id=f"call-{index}",
        )
        identities.append(identity)
        journal.claim(identity)

        if state is not ExecutionState.CLAIMED:
            _journal_transition(journal, identity, ExecutionState.AUTHORIZED_INTENT)

        if state in {
            ExecutionState.DISPATCHED,
            ExecutionState.EXECUTING,
            ExecutionState.OUTCOME_UNKNOWN,
            ExecutionState.RECONCILING,
        }:
            _journal_transition(journal, identity, ExecutionState.DISPATCHED)

        if state in {
            ExecutionState.EXECUTING,
            ExecutionState.OUTCOME_UNKNOWN,
            ExecutionState.RECONCILING,
        }:
            _journal_transition(journal, identity, ExecutionState.EXECUTING)

        if state in {
            ExecutionState.OUTCOME_UNKNOWN,
            ExecutionState.RECONCILING,
        }:
            _journal_transition(journal, identity, ExecutionState.OUTCOME_UNKNOWN)

        if state is ExecutionState.RECONCILING:
            _acquire_reconciliation(journal, identity)

    completed = make_identity(trace_id="terminal", call_id="completed")
    journal.claim(completed)
    _journal_transition(journal, completed, ExecutionState.AUTHORIZED_INTENT)
    _journal_transition(journal, completed, ExecutionState.DISPATCHED)
    _journal_transition(journal, completed, ExecutionState.EXECUTING)
    _journal_transition(journal, completed, ExecutionState.COMPLETED)

    failed = make_identity(trace_id="terminal", call_id="failed", call_index=1)
    journal.claim(failed)
    _journal_transition(journal, failed, ExecutionState.AUTHORIZED_INTENT)
    _journal_transition(journal, failed, ExecutionState.DISPATCHED)
    _journal_transition(journal, failed, ExecutionState.EXECUTING)
    _journal_transition(journal, failed, ExecutionState.OUTCOME_UNKNOWN)
    _, owner, fence_token = _acquire_reconciliation(journal, failed)
    journal.resolve_outcome_unknown(
        failed,
        ExecutionState.FAILED,
        owner=owner,
        fence_token=fence_token,
        result={"verified": False},
        note="Failure confirmed during reconciliation.",
    )

    denied = make_identity(trace_id="terminal", call_id="denied", call_index=2)
    journal.claim(denied)
    _journal_transition(journal, denied, ExecutionState.DENIED)

    records = journal.list_non_terminal()

    assert {record.identity for record in records} == set(identities)
    assert all(
        record.state not in {
            ExecutionState.COMPLETED,
            ExecutionState.FAILED,
            ExecutionState.DENIED,
            ExecutionState.REJECTED_AFTER_EFFECT,
        }
        for record in records
    )


def test_list_non_terminal_filters_by_trace_id(journal):
    first = make_identity(trace_id="trace-a", call_id="call-a")
    second = make_identity(trace_id="trace-b", call_id="call-b")

    journal.claim(first)
    journal.claim(second)

    records = journal.list_non_terminal(trace_id="trace-a")

    assert len(records) == 1
    assert records[0].identity == first


def test_list_non_terminal_does_not_change_execution_state(journal):
    identity = make_identity()
    journal.claim(identity)
    _journal_transition(journal, identity, ExecutionState.AUTHORIZED_INTENT)
    _journal_transition(journal, identity, ExecutionState.DISPATCHED)

    before = journal.get(identity)
    records = journal.list_non_terminal()
    after = journal.get(identity)

    assert len(records) == 1
    assert before.state is after.state is ExecutionState.DISPATCHED
    assert before.updated_at == after.updated_at


def test_list_non_terminal_rejects_invalid_trace_id(journal):
    for value in ("", "   ", 123):
        with pytest.raises(ValueError):
            journal.list_non_terminal(trace_id=value)


def test_list_non_terminal_returns_tuple(journal):
    journal.claim(make_identity())

    records = journal.list_non_terminal()

    assert isinstance(records, tuple)


def test_claim_once_reports_new_claim(journal):
    identity = make_identity()

    record, created = journal.claim_once(identity)

    assert created is True
    assert record.identity == identity
    assert record.state is ExecutionState.CLAIMED


def test_claim_once_reports_duplicate_claim(journal):
    identity = make_identity()

    first, first_created = journal.claim_once(identity)
    second, second_created = journal.claim_once(identity)

    assert first_created is True
    assert second_created is False
    assert first.identity == second.identity
    assert second.state is ExecutionState.CLAIMED


def test_claim_once_rejects_conflicting_identity(journal):
    first = make_identity(call_id="call-a")
    second = make_identity(call_id="call-b")

    journal.claim_once(first)

    with pytest.raises(ExecutionIdentityConflict):
        journal.claim_once(second)


def test_claim_once_is_safe_under_concurrent_calls(journal):
    from concurrent.futures import ThreadPoolExecutor

    identity = make_identity()

    def claim():
        return journal.claim_once(identity)[1]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: claim(), range(16)))

    assert results.count(True) == 1
    assert results.count(False) == 15


def test_transition_preserves_result_and_note_when_omitted(journal):
    identity = make_identity()
    journal.claim(identity)
    _journal_transition(journal, identity, ExecutionState.AUTHORIZED_INTENT)
    _journal_transition(journal, identity, ExecutionState.DISPATCHED)
    _journal_transition(journal, identity, ExecutionState.EXECUTING)
    _journal_transition(journal,
        identity,
        ExecutionState.COMPLETED,
        result={"ok": True},
        note="execution confirmed",
    )

    completed = journal.get(identity)
    assert completed.state is ExecutionState.COMPLETED
    assert completed.result == {"ok": True}
    assert completed.note == "execution confirmed"

    # Terminal states cannot transition, so test preservation on
    # an OUTCOME_UNKNOWN -> RECONCILING lifecycle instead.
    other = make_identity(
        trace_id="trace-preserve",
        call_id="call-preserve",
    )
    journal.claim(other)
    _journal_transition(journal, other, ExecutionState.AUTHORIZED_INTENT)
    _journal_transition(journal, other, ExecutionState.DISPATCHED)
    _journal_transition(journal,
        other,
        ExecutionState.OUTCOME_UNKNOWN,
        note="side effect uncertain",
    )
    record, acquired = journal.acquire_reconciliation_lease(
        other, "preservation-reconciler", ttl_seconds=30
    )

    assert acquired is True
    assert record.state is ExecutionState.RECONCILING
    assert record.note == "side effect uncertain"
    assert record.result is None


def test_transition_can_explicitly_clear_note(journal):
    identity = make_identity()
    journal.claim(identity)
    _journal_transition(journal,
        identity,
        ExecutionState.AUTHORIZED_INTENT,
        note="temporary note",
    )

    record = _journal_transition(journal,
        identity,
        ExecutionState.DISPATCHED,
        note=None,
    )

    assert record.note is None


def _acquire_reconciliation(journal, identity, *, owner="test-reconciler"):
    record, acquired = journal.acquire_reconciliation_lease(
        identity, owner, ttl_seconds=30
    )
    assert acquired is True
    return record, owner, record.fence_token


def _prepare_unknown_execution(journal, identity, *, note="outcome uncertain"):
    journal.claim(identity)
    _journal_transition(journal, identity, ExecutionState.AUTHORIZED_INTENT)
    _journal_transition(journal, identity, ExecutionState.DISPATCHED)
    _journal_transition(journal, identity, ExecutionState.EXECUTING)
    _journal_transition(journal,
        identity,
        ExecutionState.OUTCOME_UNKNOWN,
        note=note,
    )


@pytest.mark.parametrize(
    "lease_owner, lease_expires_at, lease_kind",
    [
        (None, "2999-01-01T00:00:00+00:00", "reconciliation"),
        ("old-reconciler", None, "reconciliation"),
        ("old-reconciler", "2999-01-01T00:00:00+00:00", None),
        ("old-reconciler", "2999-01-01T00:00:00+00:00", "execution"),
        ("old-reconciler", "not-a-timestamp", "reconciliation"),
    ],
)
def test_acquire_reconciliation_lease_rejects_inconsistent_lease_metadata(
    journal, lease_owner, lease_expires_at, lease_kind
):
    identity = make_identity()
    _prepare_unknown_execution(journal, identity)
    original, owner, fence_token = _acquire_reconciliation(journal, identity)

    with journal._lock:
        journal._connection.execute(
            """
            UPDATE execution_journal
            SET lease_owner = ?, lease_expires_at = ?, lease_kind = ?
            WHERE trace_id = ? AND iteration = ? AND call_index = ?
            """,
            (
                lease_owner,
                lease_expires_at,
                lease_kind,
                identity.trace_id,
                identity.iteration,
                identity.call_index,
            ),
        )

    before = journal.get(identity)
    record, acquired = journal.acquire_reconciliation_lease(
        identity, "replacement-reconciler", ttl_seconds=30
    )

    assert acquired is False
    assert record.state is before.state is ExecutionState.RECONCILING
    assert record.lease_owner == before.lease_owner == lease_owner
    assert record.lease_expires_at == before.lease_expires_at == lease_expires_at
    assert record.lease_kind == before.lease_kind == lease_kind
    assert record.fence_token == before.fence_token == fence_token



def test_reconciling_without_lease_metadata_fails_closed(journal):
    identity = make_identity()
    _prepare_unknown_execution(journal, identity)
    original, _, original_fence = _acquire_reconciliation(journal, identity)

    with journal._lock:
        journal._connection.execute(
            """
            UPDATE execution_journal
            SET lease_owner = NULL,
                lease_expires_at = NULL,
                lease_kind = NULL
            WHERE trace_id = ? AND iteration = ? AND call_index = ?
            """,
            (identity.trace_id, identity.iteration, identity.call_index),
        )

    record, acquired = journal.acquire_reconciliation_lease(
        identity, "replacement-reconciler", ttl_seconds=30
    )

    assert acquired is False
    assert record.state is ExecutionState.RECONCILING
    assert record.lease_owner is None
    assert record.lease_expires_at is None
    assert record.lease_kind is None
    assert record.fence_token == original_fence

def test_reconciliation_lease_takeover_fences_previous_owner(journal):
    identity = make_identity()
    _prepare_unknown_execution(journal, identity)
    _, old_owner, old_fence = _acquire_reconciliation(journal, identity)

    with journal._lock:
        journal._connection.execute(
            """
            UPDATE execution_journal
            SET lease_expires_at = ?
            WHERE trace_id = ? AND iteration = ? AND call_index = ?
            """,
            (
                "2000-01-01T00:00:00+00:00",
                identity.trace_id,
                identity.iteration,
                identity.call_index,
            ),
        )

    replacement, acquired = journal.acquire_reconciliation_lease(
        identity, "replacement-reconciler", ttl_seconds=30
    )

    assert acquired is True
    assert replacement.state is ExecutionState.RECONCILING
    assert replacement.lease_owner == "replacement-reconciler"
    assert replacement.fence_token == old_fence + 1

    with pytest.raises(InvalidExecutionTransition):
        journal.release_reconciliation_lease(
            identity, old_owner, old_fence
        )

    with pytest.raises(InvalidExecutionTransition):
        journal.resolve_outcome_unknown(
            identity,
            ExecutionState.COMPLETED,
            owner=old_owner,
            fence_token=old_fence,
            result={"verified": True},
            note="stale reconciler attempt",
        )

    resolved = journal.resolve_outcome_unknown(
        identity,
        ExecutionState.COMPLETED,
        owner="replacement-reconciler",
        fence_token=replacement.fence_token,
        result={"verified": True},
        note="confirmed by replacement reconciler",
    )

    assert resolved.state is ExecutionState.COMPLETED
    assert resolved.result == {"verified": True}


def test_reconciling_lease_survives_journal_reopen(tmp_path):
    path = str(tmp_path / "reconciliation-reopen.sqlite3")
    identity = make_identity()

    first = ExecutionJournal(path)
    try:
        _prepare_unknown_execution(first, identity)
        leased, owner, fence_token = _acquire_reconciliation(
            first, identity, owner="persistent-reconciler"
        )
        assert leased.state is ExecutionState.RECONCILING
    finally:
        first.close()

    second = ExecutionJournal(path)
    try:
        restored = second.get(identity)
        assert restored.state is ExecutionState.RECONCILING
        assert restored.lease_owner == owner
        assert restored.lease_kind == "reconciliation"
        assert restored.fence_token == fence_token

        resolved = second.resolve_outcome_unknown(
            identity,
            ExecutionState.COMPLETED,
            owner=owner,
            fence_token=fence_token,
            result={"reopened": True},
            note="resolved after journal reopen",
        )
        assert resolved.state is ExecutionState.COMPLETED
        assert resolved.result == {"reopened": True}
    finally:
        second.close()


def test_release_reconciliation_lease_rejects_malformed_expiry(journal):
    identity = make_identity()
    _prepare_unknown_execution(journal, identity)
    _, owner, fence_token = _acquire_reconciliation(journal, identity)

    malformed_expiry = "not-a-valid-timestamp"
    with journal._lock:
        journal._connection.execute(
            """
            UPDATE execution_journal
            SET lease_expires_at = ?
            WHERE trace_id = ? AND iteration = ? AND call_index = ?
            """,
            (malformed_expiry, identity.trace_id,
             identity.iteration, identity.call_index),
        )

    with pytest.raises(InvalidExecutionTransition, match="malformed"):
        journal.release_reconciliation_lease(
            identity, owner, fence_token
        )

    current = journal.get(identity)
    assert current.state is ExecutionState.RECONCILING
    assert current.lease_owner == owner
    assert current.lease_kind == "reconciliation"
    assert current.fence_token == fence_token
    assert current.lease_expires_at == malformed_expiry


def test_resolve_outcome_unknown_rejects_malformed_expiry(journal):
    identity = make_identity()
    _prepare_unknown_execution(journal, identity)
    _, owner, fence_token = _acquire_reconciliation(journal, identity)

    malformed_expiry = "not-a-valid-timestamp"
    with journal._lock:
        journal._connection.execute(
            """
            UPDATE execution_journal
            SET lease_expires_at = ?
            WHERE trace_id = ? AND iteration = ? AND call_index = ?
            """,
            (malformed_expiry, identity.trace_id,
             identity.iteration, identity.call_index),
        )

    with pytest.raises(InvalidExecutionTransition, match="malformed"):
        journal.resolve_outcome_unknown(
            identity,
            ExecutionState.COMPLETED,
            owner=owner,
            fence_token=fence_token,
            result={"verified": True},
            note="External evidence confirmed completion.",
        )

    current = journal.get(identity)
    assert current.state is ExecutionState.RECONCILING
    assert current.lease_owner == owner
    assert current.lease_kind == "reconciliation"
    assert current.fence_token == fence_token
    assert current.lease_expires_at == malformed_expiry


@pytest.mark.parametrize(
    "target",
    [
        ExecutionState.COMPLETED,
        ExecutionState.FAILED,
        ExecutionState.DENIED,
        ExecutionState.REJECTED_AFTER_EFFECT,
    ],
)
def test_resolve_outcome_unknown_commits_terminal_result(
    journal, target
):
    identity = make_identity()
    _prepare_unknown_execution(journal, identity)
    _, owner, fence_token = _acquire_reconciliation(journal, identity)

    record = journal.resolve_outcome_unknown(
        identity,
        target,
        owner=owner,
        fence_token=fence_token,
        result={"verified": True},
        note="External evidence confirmed the outcome.",
    )

    assert record.state is target
    assert record.result == {"verified": True}
    assert record.note == "External evidence confirmed the outcome."


TERMINAL_STATES = (
    ExecutionState.COMPLETED,
    ExecutionState.FAILED,
    ExecutionState.DENIED,
    ExecutionState.REJECTED_AFTER_EFFECT,
)


@pytest.mark.parametrize("target", TERMINAL_STATES)
def test_resolve_outcome_unknown_reaches_terminal_state(journal, target):
    identity = make_identity()
    _prepare_unknown_execution(journal, identity)
    _, owner, fence_token = _acquire_reconciliation(journal, identity)

    record = journal.resolve_outcome_unknown(
        identity,
        target,
        owner=owner,
        fence_token=fence_token,
        result={"evidence": "provider-log", "attempt": 1},
        note="confirmed via provider log",
    )

    assert record.state is target
    assert record.result == {"evidence": "provider-log", "attempt": 1}
    assert record.note == "confirmed via provider log"


@pytest.mark.parametrize(
    "target",
    [
        ExecutionState.CLAIMED,
        ExecutionState.AUTHORIZED_INTENT,
        ExecutionState.DISPATCHED,
        ExecutionState.EXECUTING,
        ExecutionState.OUTCOME_UNKNOWN,
        ExecutionState.RECONCILING,
    ],
)
def test_resolve_rejects_non_terminal_target(journal, target):
    identity = make_identity()
    _prepare_unknown_execution(journal, identity)
    _, owner, fence_token = _acquire_reconciliation(journal, identity)

    with pytest.raises(InvalidExecutionTransition):
        journal.resolve_outcome_unknown(
            identity,
            target,
            owner=owner,
            fence_token=fence_token,
            result=None,
            note="not terminal",
        )

    current = journal.get(identity)
    assert current.state is ExecutionState.RECONCILING
    assert current.lease_owner == owner
    assert current.fence_token == fence_token


@pytest.mark.parametrize("note", ["", "   ", "\n\t "])
def test_resolve_rejects_blank_note(journal, note):
    identity = make_identity()
    _prepare_unknown_execution(journal, identity)
    _, owner, fence_token = _acquire_reconciliation(journal, identity)

    with pytest.raises(ValueError):
        journal.resolve_outcome_unknown(
            identity,
            ExecutionState.COMPLETED,
            owner=owner,
            fence_token=fence_token,
            result=None,
            note=note,
        )


def test_resolve_rejects_unclaimed_identity(journal):
    identity = make_identity()

    with pytest.raises(KeyError):
        journal.resolve_outcome_unknown(
            identity,
            ExecutionState.COMPLETED,
            owner="test-reconciler",
            fence_token=1,
            result=None,
            note="never claimed",
        )


@pytest.mark.parametrize(
    "stage",
    [
        ExecutionState.CLAIMED,
        ExecutionState.AUTHORIZED_INTENT,
        ExecutionState.DISPATCHED,
        ExecutionState.EXECUTING,
    ],
)
def test_resolve_rejects_record_not_yet_uncertain(journal, stage):
    identity = make_identity()
    journal.claim(identity)
    for step in (
        ExecutionState.AUTHORIZED_INTENT,
        ExecutionState.DISPATCHED,
        ExecutionState.EXECUTING,
    ):
        if stage is ExecutionState.CLAIMED:
            break
        _journal_transition(journal, identity, step)
        if step is stage:
            break

    with pytest.raises(InvalidExecutionTransition):
        journal.resolve_outcome_unknown(
            identity,
            ExecutionState.COMPLETED,
            owner="test-reconciler",
            fence_token=1,
            result=None,
            note="too early",
        )

    assert journal.get(identity).state is stage


def test_resolve_is_rejected_on_already_terminal_record(journal):
    identity = make_identity()
    _prepare_unknown_execution(journal, identity)
    _, owner, fence_token = _acquire_reconciliation(journal, identity)
    journal.resolve_outcome_unknown(
        identity,
        ExecutionState.COMPLETED,
        owner=owner,
        fence_token=fence_token,
        result={"ok": True},
        note="first pass",
    )

    with pytest.raises(InvalidExecutionTransition):
        journal.resolve_outcome_unknown(
            identity,
            ExecutionState.FAILED,
            owner=owner,
            fence_token=fence_token,
            result={"ok": False},
            note="second pass",
        )

    record = journal.get(identity)
    assert record.state is ExecutionState.COMPLETED
    assert record.result == {"ok": True}
    assert record.note == "first pass"


def test_resolve_accepts_record_already_reconciling(journal):
    """Regression: RECONCILING must not be a dead end."""
    identity = make_identity()
    _prepare_unknown_execution(journal, identity)
    _, owner, fence_token = _acquire_reconciliation(journal, identity)

    record = journal.resolve_outcome_unknown(
        identity,
        ExecutionState.FAILED,
        owner=owner,
        fence_token=fence_token,
        result={"evidence": "timeout"},
        note="provider reports failure",
    )

    assert record.state is ExecutionState.FAILED
    assert record.result == {"evidence": "timeout"}


def test_resolve_removes_record_from_pending(journal):
    identity = make_identity()
    _prepare_unknown_execution(journal, identity)
    assert identity in {r.identity for r in journal.pending_outcome_unknown()}
    _, owner, fence_token = _acquire_reconciliation(journal, identity)

    journal.resolve_outcome_unknown(
        identity,
        ExecutionState.DENIED,
        owner=owner,
        fence_token=fence_token,
        result=None,
        note="policy rejected at reconcile time",
    )

    assert identity not in {
        r.identity for r in journal.pending_outcome_unknown()
    }


def test_resolve_overwrites_uncertainty_note_with_evidence_note(journal):
    identity = make_identity()
    _prepare_unknown_execution(journal, identity, note="socket reset mid-flight")
    _, owner, fence_token = _acquire_reconciliation(journal, identity)

    record = journal.resolve_outcome_unknown(
        identity,
        ExecutionState.COMPLETED,
        owner=owner,
        fence_token=fence_token,
        result={"receipt": "rcpt_9f2"},
        note="receipt found in provider ledger",
    )

    assert record.note == "receipt found in provider ledger"
    assert record.note != "socket reset mid-flight"
    assert record.result == {"receipt": "rcpt_9f2"}

def test_legacy_database_migrates_without_losing_records(tmp_path):
    import json
    import sqlite3

    database = tmp_path / "legacy-execution.sqlite3"
    identity = make_identity()
    result = {"written": True, "bytes": 5}
    created_at = "2026-01-01T00:00:00+00:00"
    updated_at = "2026-01-01T00:01:00+00:00"

    # Construct the pre-lease schema.
    connection = sqlite3.connect(database)
    connection.execute("""
        CREATE TABLE execution_journal (
            trace_id TEXT NOT NULL,
            iteration INTEGER NOT NULL,
            call_index INTEGER NOT NULL,
            call_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            args_hash TEXT NOT NULL,
            state TEXT NOT NULL,
            result_json TEXT,
            note TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (trace_id, iteration, call_index)
        )
    """)
    connection.execute(
        """
        INSERT INTO execution_journal (
            trace_id, iteration, call_index, call_id,
            tool_name, args_hash, state, result_json,
            note, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            identity.trace_id,
            identity.iteration,
            identity.call_index,
            identity.call_id,
            identity.tool_name,
            identity.args_hash,
            ExecutionState.COMPLETED.value,
            json.dumps(result),
            "legacy record preserved",
            created_at,
            updated_at,
        ),
    )
    connection.commit()
    connection.close()

    # Opening the journal must migrate the old schema.
    migrated = ExecutionJournal(str(database))
    try:
        record = migrated.get(identity)

        assert record.state is ExecutionState.COMPLETED
        assert record.result == result
        assert record.note == "legacy record preserved"
        assert record.created_at == created_at
        assert record.updated_at == updated_at

        assert record.lease_owner is None
        assert record.lease_expires_at is None
        assert record.lease_kind is None
        assert record.fence_token == 0
        assert record.attempts == 0
        assert record.side_effect_possible is False
        assert record.authorization_grant_id is None
        assert record.started_at is None
        assert record.completed_at is None
    finally:
        migrated.close()

    # Reopening an already migrated database must be safe.
    reopened = ExecutionJournal(str(database))
    try:
        record = reopened.get(identity)
        assert record.state is ExecutionState.COMPLETED
        assert record.result == result
        assert record.note == "legacy record preserved"

        columns = {
            row["name"]
            for row in reopened._connection.execute(
                "PRAGMA table_info(execution_journal)"
            ).fetchall()
        }
        assert {
            "lease_owner",
            "lease_expires_at",
            "lease_kind",
            "fence_token",
            "attempts",
            "side_effect_possible",
            "authorization_grant_id",
            "started_at",
            "completed_at",
        }.issubset(columns)
    finally:
        reopened.close()

def test_execution_lease_acquires_new_claim(journal):
    identity = make_identity()
    journal.claim(identity)

    record, acquired = journal.acquire_execution_lease(
        identity,
        "worker-a",
        ttl_seconds=30,
    )

    assert acquired is True
    assert record.lease_owner == "worker-a"
    assert record.lease_kind == "execution"
    assert record.fence_token == 1
    assert record.attempts == 1
    assert record.side_effect_possible is False
    assert record.lease_expires_at is not None


def test_execution_lease_rejects_active_second_owner(journal):
    identity = make_identity()
    journal.claim(identity)

    first, acquired_first = journal.acquire_execution_lease(
        identity, "worker-a"
    )
    second, acquired_second = journal.acquire_execution_lease(
        identity, "worker-b"
    )

    assert acquired_first is True
    assert acquired_second is False
    assert second.lease_owner == "worker-a"
    assert second.fence_token == first.fence_token
    assert second.attempts == 1


def test_execution_lease_reclaims_expired_safe_claim(journal):
    identity = make_identity()
    journal.claim(identity)

    first, acquired_first = journal.acquire_execution_lease(
        identity, "worker-a"
    )
    assert acquired_first is True

    with journal._lock:
        journal._connection.execute(
            """
            UPDATE execution_journal
            SET lease_expires_at = ?
            WHERE trace_id = ? AND iteration = ? AND call_index = ?
            """,
            (
                "2000-01-01T00:00:00+00:00",
                identity.trace_id,
                identity.iteration,
                identity.call_index,
            ),
        )

    second, acquired_second = journal.acquire_execution_lease(
        identity, "worker-b"
    )

    assert acquired_second is True
    assert second.lease_owner == "worker-b"
    assert second.fence_token == first.fence_token + 1
    assert second.attempts == first.attempts + 1


def test_execution_lease_never_reclaims_dispatched_record(journal):
    identity = make_identity()
    journal.claim(identity)
    _journal_transition(journal, identity, ExecutionState.AUTHORIZED_INTENT)
    _journal_transition(journal, identity, ExecutionState.DISPATCHED)

    record, acquired = journal.acquire_execution_lease(
        identity, "worker-a"
    )

    assert acquired is False
    assert record.state is ExecutionState.DISPATCHED
    assert record.lease_owner == "test-execution-worker"
    assert record.lease_kind == "execution"
    assert record.fence_token == 1
    assert record.attempts == 1




def test_transition_rejects_wrong_execution_owner(journal):
    identity = make_identity()
    journal.claim(identity)
    record, acquired = journal.acquire_execution_lease(identity, "worker-a")

    assert acquired is True

    with pytest.raises(InvalidExecutionTransition):
        journal.transition(
            identity,
            ExecutionState.AUTHORIZED_INTENT,
            owner="worker-b",
            fence_token=record.fence_token,
        )

    assert journal.get(identity).state is ExecutionState.CLAIMED


def test_transition_rejects_stale_fence_token(journal):
    identity = make_identity()
    journal.claim(identity)

    first, acquired = journal.acquire_execution_lease(
        identity, "worker-a"
    )
    assert acquired is True

    with journal._lock:
        journal._connection.execute(
            """
            UPDATE execution_journal
            SET lease_expires_at = ?
            WHERE trace_id = ? AND iteration = ? AND call_index = ?
            """,
            (
                "2000-01-01T00:00:00+00:00",
                identity.trace_id,
                identity.iteration,
                identity.call_index,
            ),
        )

    second, acquired = journal.acquire_execution_lease(
        identity, "worker-b"
    )
    assert acquired is True
    assert second.fence_token == first.fence_token + 1

    with pytest.raises(InvalidExecutionTransition):
        journal.transition(
            identity,
            ExecutionState.AUTHORIZED_INTENT,
            owner="worker-a",
            fence_token=first.fence_token,
        )

    current = journal.get(identity)
    assert current.state is ExecutionState.CLAIMED
    assert current.lease_owner == "worker-b"
    assert current.fence_token == second.fence_token


def test_transition_rejects_expired_execution_lease(journal):
    identity = make_identity()
    journal.claim(identity)

    record, acquired = journal.acquire_execution_lease(
        identity, "worker-a"
    )
    assert acquired is True

    with journal._lock:
        journal._connection.execute(
            """
            UPDATE execution_journal
            SET lease_expires_at = ?
            WHERE trace_id = ? AND iteration = ? AND call_index = ?
            """,
            (
                "2000-01-01T00:00:00+00:00",
                identity.trace_id,
                identity.iteration,
                identity.call_index,
            ),
        )

    with pytest.raises(InvalidExecutionTransition):
        journal.transition(
            identity,
            ExecutionState.AUTHORIZED_INTENT,
            owner="worker-a",
            fence_token=record.fence_token,
        )

    assert journal.get(identity).state is ExecutionState.CLAIMED


def test_release_execution_lease_preserves_safe_claim(journal):
    identity = make_identity()
    journal.claim(identity)

    acquired_record, acquired = journal.acquire_execution_lease(
        identity, "worker-a"
    )
    assert acquired is True

    released = journal.release_execution_lease(
        identity,
        owner="worker-a",
        fence_token=acquired_record.fence_token,
    )

    assert released.state is ExecutionState.CLAIMED
    assert released.side_effect_possible is False
    assert released.lease_owner is None
    assert released.lease_expires_at is None
    assert released.lease_kind is None
    assert released.fence_token == acquired_record.fence_token
    assert released.attempts == acquired_record.attempts

    next_record, next_acquired = journal.acquire_execution_lease(
        identity, "worker-b"
    )

    assert next_acquired is True
    assert next_record.lease_owner == "worker-b"
    assert next_record.fence_token == acquired_record.fence_token + 1


def test_release_execution_lease_rejects_dispatched_record(journal):
    identity = make_identity()
    journal.claim(identity)

    _journal_transition(
        journal, identity, ExecutionState.AUTHORIZED_INTENT
    )
    dispatched = _journal_transition(
        journal, identity, ExecutionState.DISPATCHED
    )

    with pytest.raises(InvalidExecutionTransition):
        journal.release_execution_lease(
            identity,
            owner="test-execution-worker",
            fence_token=dispatched.fence_token,
        )

    current = journal.get(identity)
    assert current.state is ExecutionState.DISPATCHED
    assert current.side_effect_possible is True
    assert current.lease_owner == "test-execution-worker"


def test_transition_persists_lifecycle_metadata(journal):
    identity = make_identity()
    journal.claim(identity)

    authorized = _journal_transition(
        journal, identity, ExecutionState.AUTHORIZED_INTENT
    )
    assert authorized.started_at is None
    assert authorized.completed_at is None

    dispatched = _journal_transition(
        journal, identity, ExecutionState.DISPATCHED
    )
    assert dispatched.side_effect_possible is True
    assert dispatched.lease_owner == "test-execution-worker"

    executing = _journal_transition(
        journal, identity, ExecutionState.EXECUTING
    )
    assert executing.started_at is not None
    assert executing.completed_at is None

    completed = _journal_transition(
        journal, identity, ExecutionState.COMPLETED
    )
    assert completed.completed_at is not None
    assert completed.lease_owner is None
    assert completed.lease_expires_at is None
    assert completed.lease_kind is None

def test_execution_lease_requires_existing_claim(journal):
    identity = make_identity()

    with pytest.raises(KeyError):
        journal.acquire_execution_lease(identity, "worker-a")


@pytest.mark.parametrize(
    "owner,ttl",
    [
        ("", 30),
        ("   ", 30),
        ("worker-a", 0),
        ("worker-a", -1),
        ("worker-a", True),
        ("worker-a", float("inf")),
        ("worker-a", float("nan")),
    ],
)
def test_execution_lease_rejects_invalid_arguments(journal, owner, ttl):
    identity = make_identity()
    journal.claim(identity)

    with pytest.raises(ValueError):
        journal.acquire_execution_lease(
            identity, owner, ttl_seconds=ttl
        )


def test_execution_lease_is_atomic_across_connections(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    database = str(tmp_path / "multi-connection.sqlite3")
    first_journal = ExecutionJournal(database)
    second_journal = ExecutionJournal(database)
    identity = make_identity()

    try:
        first_journal.claim(identity)

        def acquire(journal, owner):
            return journal.acquire_execution_lease(
                identity, owner
            )[1]

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(
                lambda item: acquire(*item),
                [
                    (first_journal, "worker-a"),
                    (second_journal, "worker-b"),
                ],
            ))

        assert results.count(True) == 1
        assert results.count(False) == 1

        record = first_journal.get(identity)
        assert record.fence_token == 1
        assert record.attempts == 1
    finally:
        first_journal.close()
        second_journal.close()

def test_recover_expired_execution_lease_marks_outcome_unknown(journal):
    identity = make_identity()
    journal.claim(identity)

    _journal_transition(journal, identity, ExecutionState.AUTHORIZED_INTENT)
    dispatched = _journal_transition(
        journal, identity, ExecutionState.DISPATCHED
    )
    executing = _journal_transition(
        journal, identity, ExecutionState.EXECUTING
    )

    with journal._lock:
        journal._connection.execute(
            """
            UPDATE execution_journal
            SET lease_expires_at = ?
            WHERE trace_id = ? AND iteration = ? AND call_index = ?
            """,
            (
                "2000-01-01T00:00:00+00:00",
                identity.trace_id,
                identity.iteration,
                identity.call_index,
            ),
        )

    recovered = journal.recover_expired_execution_leases()

    assert len(recovered) == 1
    record = journal.get(identity)
    assert record.state is ExecutionState.OUTCOME_UNKNOWN
    assert record.side_effect_possible is True
    assert record.lease_owner is None
    assert record.lease_expires_at is None
    assert record.lease_kind is None
    assert record.fence_token == executing.fence_token + 1
    assert "was not replayed" in record.note
    assert journal.recover_expired_execution_leases() == []


def test_recovered_execution_rejects_stale_worker_transition(journal):
    identity = make_identity()
    journal.claim(identity)

    _journal_transition(
        journal, identity, ExecutionState.AUTHORIZED_INTENT
    )
    dispatched = _journal_transition(
        journal, identity, ExecutionState.DISPATCHED
    )
    executing = _journal_transition(
        journal, identity, ExecutionState.EXECUTING
    )

    old_owner = executing.lease_owner
    old_fence = executing.fence_token
    assert old_owner is not None

    with journal._lock:
        journal._connection.execute(
            """
            UPDATE execution_journal
            SET lease_expires_at = ?
            WHERE trace_id = ? AND iteration = ? AND call_index = ?
            """,
            (
                "2000-01-01T00:00:00+00:00",
                identity.trace_id,
                identity.iteration,
                identity.call_index,
            ),
        )

    recovered = journal.recover_expired_execution_leases()
    assert len(recovered) == 1

    current = journal.get(identity)
    assert current.state is ExecutionState.OUTCOME_UNKNOWN
    assert current.side_effect_possible is True
    assert current.lease_owner is None
    assert current.lease_kind is None
    assert current.fence_token == old_fence + 1

    with pytest.raises(InvalidExecutionTransition):
        journal.transition(
            identity,
            ExecutionState.COMPLETED,
            owner=old_owner,
            fence_token=old_fence,
            result={"status": "stale-worker-result"},
        )

    unchanged = journal.get(identity)
    assert unchanged.state is ExecutionState.OUTCOME_UNKNOWN
    assert unchanged.result is None
    assert unchanged.fence_token == old_fence + 1
