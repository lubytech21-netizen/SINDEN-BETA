import asyncio
import sqlite3
from datetime import datetime, timezone
from threading import Event

import pytest

from sinden.agent.orchestration.evidence import (
    ReconciliationEvidence,
    ReconciliationVerdict,
)
from sinden.agent.orchestration.reconciler import ExecutionReconciler
from sinden_beta.distributed.scheduler import recovery_loop, start_recovery_scheduler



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


def test_recovery_loop_runs_both_checks_and_stops():
    async def run_test():
        calls = []
        cycle_completed = Event()
        stop_event = asyncio.Event()

        def recover():
            calls.append("recover")
            return {"recovered": 2, "failed": 1}

        def mark_stale(timeout_seconds):
            calls.append(("mark_stale", timeout_seconds))
            cycle_completed.set()
            return 1

        task = asyncio.create_task(
            recovery_loop(
                interval_seconds=60,
                heartbeat_timeout_seconds=120,
                stop_event=stop_event,
                recover=recover,
                mark_stale=mark_stale,
            )
        )

        try:
            completed = await asyncio.to_thread(
                cycle_completed.wait,
                3,
            )
            assert completed, "Recovery cycle did not complete."
        finally:
            stop_event.set()
            await asyncio.wait_for(task, timeout=3)

        assert calls == [
            "recover",
            ("mark_stale", 120),
        ]

    asyncio.run(run_test())


@pytest.mark.parametrize(
    "interval, heartbeat_timeout",
    [
        (0, 120),
        (15, 0),
        (True, 120),
        (1.5, 120),
        (15, True),
        (15, 1.5),
    ],
)
def test_recovery_loop_rejects_invalid_intervals(
    interval,
    heartbeat_timeout,
):
    async def run_test():
        with pytest.raises(ValueError):
            await recovery_loop(
                interval_seconds=interval,
                heartbeat_timeout_seconds=heartbeat_timeout,
            )

    asyncio.run(run_test())
from sinden_beta import api


def test_api_lifespan_starts_and_stops_scheduler(monkeypatch):
    calls = []

    monkeypatch.setattr(
        api.store,
        "connect_mongodb",
        lambda: True,
    )
    monkeypatch.setattr(
        api.store,
        "close_mongodb",
        lambda: calls.append("database_closed"),
    )
    monkeypatch.setattr(
        api.firebase_store,
        "initialize_firebase",
        lambda: True,
    )

    async def run_test():
        async def wait_for_stop(stop_event):
            await stop_event.wait()

        def fake_start(*, journal=None, reconcile=None):
            stop_event = asyncio.Event()
            task = asyncio.create_task(wait_for_stop(stop_event))
            calls.append("scheduler_started")
            return stop_event, [task]

        monkeypatch.setattr(
            api.scheduler,
            "start_recovery_scheduler",
            fake_start,
        )

        async with api.lifespan(api.app):
            assert "scheduler_started" in calls
            assert "database_closed" not in calls

        assert "database_closed" in calls

    asyncio.run(run_test())


def test_api_lifespan_skips_scheduler_without_mongodb(monkeypatch):
    calls = []

    monkeypatch.setattr(
        api.store,
        "connect_mongodb",
        lambda: False,
    )
    monkeypatch.setattr(
        api.store,
        "close_mongodb",
        lambda: calls.append("database_closed"),
    )
    monkeypatch.setattr(
        api.firebase_store,
        "initialize_firebase",
        lambda: True,
    )

    def forbidden_scheduler():
        pytest.fail("Scheduler must not start without MongoDB.")

    monkeypatch.setattr(
        api.scheduler,
        "start_recovery_scheduler",
        forbidden_scheduler,
    )

    async def run_test():
        async with api.lifespan(api.app):
            assert "database_closed" not in calls

        assert "database_closed" in calls

    asyncio.run(run_test())


@pytest.mark.parametrize("interval", [0, -1, True, 1.5])
def test_start_scheduler_rejects_invalid_interval(interval):
    with pytest.raises(ValueError):
        start_recovery_scheduler(interval_seconds=interval)


def test_recovery_loop_runs_stale_check_when_task_recovery_fails():
    async def run_test():
        calls = []
        stop_event = asyncio.Event()

        def recover():
            calls.append("recover")
            raise RuntimeError("simulated recovery failure")

        def mark_stale(timeout_seconds):
            calls.append(("mark_stale", timeout_seconds))
            stop_event.set()
            return 1

        await asyncio.wait_for(
            recovery_loop(
                interval_seconds=60,
                heartbeat_timeout_seconds=120,
                stop_event=stop_event,
                recover=recover,
                mark_stale=mark_stale,
            ),
            timeout=3,
        )

        assert calls == [
            "recover",
            ("mark_stale", 120),
        ]

    asyncio.run(run_test())


def test_api_lifespan_closes_database_when_scheduler_fails(monkeypatch):
    calls = []

    monkeypatch.setattr(
        api.store,
        "connect_mongodb",
        lambda: True,
    )
    monkeypatch.setattr(
        api.store,
        "close_mongodb",
        lambda: calls.append("database_closed"),
    )
    monkeypatch.setattr(
        api.firebase_store,
        "initialize_firebase",
        lambda: True,
    )

    async def run_test():
        async def fail_after_stop(stop_event):
            await stop_event.wait()
            calls.append("scheduler_stopped")
            raise RuntimeError("simulated scheduler shutdown failure")

        def fake_start(*, journal=None, reconcile=None):
            stop_event = asyncio.Event()
            task = asyncio.create_task(fail_after_stop(stop_event))
            return stop_event, [task]

        monkeypatch.setattr(
            api.scheduler,
            "start_recovery_scheduler",
            fake_start,
        )

        with pytest.raises(
            RuntimeError,
            match="simulated scheduler shutdown failure",
        ):
            async with api.lifespan(api.app):
                assert "database_closed" not in calls

        assert "scheduler_stopped" in calls
        assert "database_closed" in calls

    asyncio.run(run_test())

from sinden.agent.orchestration.identity import ExecutionIdentity
from sinden.agent.orchestration.journal import (
    ExecutionJournal,
    ExecutionState,
)
from sinden.llm.interface import ToolCall
from sinden_beta.distributed.scheduler import journal_reconcile_loop


def _create_unknown_journal_record(tmp_path):
    journal = ExecutionJournal(
        str(tmp_path / "reconcile-test.sqlite3")
    )
    call = ToolCall(
        id="reconcile-call",
        name="workspace_write",
        arguments={"path": "test.txt", "content": "hello"},
    )
    identity = ExecutionIdentity.from_tool_call(
        trace_id="reconcile-trace",
        iteration=0,
        call_index=0,
        call=call,
    )

    journal.claim(identity)
    _journal_transition(journal, identity, ExecutionState.AUTHORIZED_INTENT)
    _journal_transition(journal, identity, ExecutionState.DISPATCHED)
    _journal_transition(journal, identity, ExecutionState.EXECUTING)
    _journal_transition(journal, identity, ExecutionState.OUTCOME_UNKNOWN)

    return journal, identity


def _scheduler_evidence(identity, verdict):
    completed = verdict is ReconciliationVerdict.COMPLETED
    conclusive = verdict is not ReconciliationVerdict.INCONCLUSIVE

    return ReconciliationEvidence(
        identity=identity,
        verdict=verdict,
        source="trusted-test-resolver",
        reason="Verified durable operation receipt.",
        observed_at=datetime.now(timezone.utc),
        evidence_ref="receipt://test/operation-123" if conclusive else None,
        evidence_digest="b" * 64 if conclusive else None,
        result_available=completed,
        result={"verified": True} if completed else None,
    )


class _SchedulerStaticResolver:
    def __init__(self, evidence=None, stop_event=None, error=None):
        self.evidence = evidence
        self.stop_event = stop_event
        self.error = error
        self.calls = 0

    def inspect(self, record):
        self.calls += 1
        if self.stop_event is not None:
            self.stop_event.set()
        if self.error is not None:
            raise self.error
        return self.evidence


def test_journal_reconcile_none_preserves_unknown_outcome(tmp_path):
    async def run_test():
        journal, identity = _create_unknown_journal_record(tmp_path)
        stop_event = asyncio.Event()
        resolver = _SchedulerStaticResolver(
            evidence=_scheduler_evidence(
                identity, ReconciliationVerdict.INCONCLUSIVE
            ),
            stop_event=stop_event,
        )
        reconciler = ExecutionReconciler({"workspace_write": resolver})

        try:
            await asyncio.wait_for(
                journal_reconcile_loop(
                    journal=journal,
                    interval_seconds=60,
                    stop_event=stop_event,
                    reconcile=reconciler,
                ),
                timeout=3,
            )
            record = journal.get(identity)
            assert record.state is ExecutionState.OUTCOME_UNKNOWN
            assert resolver.calls == 1
        finally:
            journal.close()

    asyncio.run(run_test())


def test_journal_reconcile_exception_preserves_unknown_outcome(tmp_path):
    async def run_test():
        journal, identity = _create_unknown_journal_record(tmp_path)
        stop_event = asyncio.Event()
        resolver = _SchedulerStaticResolver(
            stop_event=stop_event,
            error=RuntimeError("inspection unavailable"),
        )
        reconciler = ExecutionReconciler({"workspace_write": resolver})

        try:
            await asyncio.wait_for(
                journal_reconcile_loop(
                    journal=journal,
                    interval_seconds=60,
                    stop_event=stop_event,
                    reconcile=reconciler,
                ),
                timeout=3,
            )
            record = journal.get(identity)
            assert record.state is ExecutionState.OUTCOME_UNKNOWN
            assert resolver.calls == 1
        finally:
            journal.close()

    asyncio.run(run_test())


def test_journal_reconcile_success_persists_evidence(tmp_path):
    async def run_test():
        journal, identity = _create_unknown_journal_record(tmp_path)
        stop_event = asyncio.Event()
        evidence = _scheduler_evidence(
            identity, ReconciliationVerdict.COMPLETED
        )
        resolver = _SchedulerStaticResolver(
            evidence=evidence,
            stop_event=stop_event,
        )
        reconciler = ExecutionReconciler({"workspace_write": resolver})

        try:
            await asyncio.wait_for(
                journal_reconcile_loop(
                    journal=journal,
                    interval_seconds=60,
                    stop_event=stop_event,
                    reconcile=reconciler,
                ),
                timeout=3,
            )
            record = journal.get(identity)
            assert record.state is ExecutionState.COMPLETED
            assert record.result == {"verified": True}
            assert "receipt://test/operation-123" in record.note
            assert "sha256=" + "b" * 64 in record.note
            assert resolver.calls == 1
        finally:
            journal.close()

    asyncio.run(run_test())


def test_journal_reconcile_invalid_callback_result_preserves_unknown(tmp_path):
    async def run_test():
        journal, identity = _create_unknown_journal_record(tmp_path)
        stop_event = asyncio.Event()
        resolver = _SchedulerStaticResolver(
            evidence=ExecutionState.COMPLETED,
            stop_event=stop_event,
        )
        reconciler = ExecutionReconciler({"workspace_write": resolver})

        try:
            await asyncio.wait_for(
                journal_reconcile_loop(
                    journal=journal,
                    interval_seconds=60,
                    stop_event=stop_event,
                    reconcile=reconciler,
                ),
                timeout=3,
            )
            record = journal.get(identity)
            assert record.state is ExecutionState.OUTCOME_UNKNOWN
            assert record.result is None
            assert resolver.calls == 1
        finally:
            journal.close()

    asyncio.run(run_test())


def test_api_lifespan_runs_journal_scheduler_without_mongodb(monkeypatch):
    calls = []

    monkeypatch.setattr(api.store, "connect_mongodb", lambda: False)
    monkeypatch.setattr(
        api.store, "close_mongodb",
        lambda: calls.append("database_closed"),
    )
    monkeypatch.setattr(
        api.firebase_store, "initialize_firebase", lambda: True
    )

    async def run_test():
        async def wait_for_stop(stop_event):
            await stop_event.wait()
            calls.append("journal_stopped")

        def start_journal(*, journal, reconcile):
            calls.append(("journal_started", isinstance(journal, api.ExecutionJournal)))
            stop_event = asyncio.Event()
            task = asyncio.create_task(wait_for_stop(stop_event))
            return stop_event, [task]

        def forbidden_recovery(*args, **kwargs):
            pytest.fail("Distributed recovery must not start without MongoDB.")

        monkeypatch.setattr(
            api.scheduler, "start_journal_reconciliation_scheduler",
            start_journal,
        )
        monkeypatch.setattr(
            api.scheduler, "start_recovery_scheduler",
            forbidden_recovery,
        )

        async with api.lifespan(api.app):
            assert ("journal_started", True) in calls
            assert "database_closed" not in calls

        assert "journal_stopped" in calls
        assert calls.index("journal_stopped") < calls.index("database_closed")

    asyncio.run(run_test())


def test_api_lifespan_stops_both_schedulers_before_database_close(monkeypatch):
    calls = []

    def close_database():
        assert "journal_stopped" in calls
        assert "recovery_stopped" in calls
        calls.append("database_closed")

    monkeypatch.setattr(api.store, "connect_mongodb", lambda: True)
    monkeypatch.setattr(api.store, "close_mongodb", close_database)
    monkeypatch.setattr(
        api.firebase_store, "initialize_firebase", lambda: True
    )

    async def run_test():
        async def wait_for_stop(stop_event, label):
            await stop_event.wait()
            calls.append(label)

        def make_scheduler(label):
            stop_event = asyncio.Event()
            task = asyncio.create_task(wait_for_stop(stop_event, label))
            return stop_event, [task]

        def start_journal(*, journal, reconcile):
            calls.append("journal_started")
            return make_scheduler("journal_stopped")

        def start_recovery():
            calls.append("recovery_started")
            return make_scheduler("recovery_stopped")

        monkeypatch.setattr(
            api.scheduler, "start_journal_reconciliation_scheduler",
            start_journal,
        )
        monkeypatch.setattr(
            api.scheduler, "start_recovery_scheduler",
            start_recovery,
        )

        async with api.lifespan(api.app):
            assert "journal_started" in calls
            assert "recovery_started" in calls
            assert "database_closed" not in calls

        assert calls.index("journal_stopped") < calls.index("database_closed")
        assert calls.index("recovery_stopped") < calls.index("database_closed")

    asyncio.run(run_test())


@pytest.mark.parametrize("interval", [0, -1, True, 1.5])
def test_start_journal_scheduler_rejects_invalid_interval(interval):
    from sinden_beta.distributed.scheduler import (
        start_journal_reconciliation_scheduler,
    )

    with pytest.raises(ValueError):
        start_journal_reconciliation_scheduler(
            journal=object(),
            interval_seconds=interval,
        )


def test_start_recovery_scheduler_validates_journal_interval_before_task_creation():
    with pytest.raises(ValueError):
        start_recovery_scheduler(
            journal=object(),
            journal_interval_seconds=0,
        )


def test_api_lifespan_recreates_journal_connection_on_repeated_cycles(monkeypatch):
    journals = []

    monkeypatch.setattr(api.store, "connect_mongodb", lambda: False)
    monkeypatch.setattr(api.store, "close_mongodb", lambda: None)
    monkeypatch.setattr(api.firebase_store, "initialize_firebase", lambda: True)

    async def run_test():
        async def wait_for_stop(stop_event):
            await stop_event.wait()

        def start_journal(*, journal, reconcile):
            journals.append(journal)
            stop_event = asyncio.Event()
            task = asyncio.create_task(wait_for_stop(stop_event))
            return stop_event, [task]

        monkeypatch.setattr(
            api.scheduler,
            "start_journal_reconciliation_scheduler",
            start_journal,
        )

        for _ in range(2):
            async with api.lifespan(api.app):
                active = api.app.state.journal
                assert active is journals[-1]
                assert active._connection.execute("SELECT 1").fetchone()[0] == 1

        assert len(journals) == 2
        assert journals[0] is not journals[1]

        for closed_journal in journals:
            with pytest.raises(sqlite3.ProgrammingError):
                closed_journal._connection.execute("SELECT 1")

    asyncio.run(run_test())


def test_api_lifespan_cleans_up_when_recovery_scheduler_start_fails(monkeypatch):
    calls = []
    journals = []

    monkeypatch.setattr(api.store, "connect_mongodb", lambda: True)
    monkeypatch.setattr(
        api.store,
        "close_mongodb",
        lambda: calls.append("database_closed"),
    )
    monkeypatch.setattr(
        api.firebase_store,
        "initialize_firebase",
        lambda: True,
    )

    async def run_test():
        async def wait_for_stop(stop_event):
            await stop_event.wait()
            calls.append("journal_scheduler_stopped")

        def start_journal(*, journal, reconcile):
            journals.append(journal)
            stop_event = asyncio.Event()
            task = asyncio.create_task(wait_for_stop(stop_event))
            calls.append("journal_scheduler_started")
            return stop_event, [task]

        def fail_recovery_start():
            calls.append("recovery_start_failed")
            raise RuntimeError("simulated recovery startup failure")

        monkeypatch.setattr(
            api.scheduler,
            "start_journal_reconciliation_scheduler",
            start_journal,
        )
        monkeypatch.setattr(
            api.scheduler,
            "start_recovery_scheduler",
            fail_recovery_start,
        )

        with pytest.raises(
            RuntimeError,
            match="simulated recovery startup failure",
        ):
            async with api.lifespan(api.app):
                pytest.fail("Lifespan must not yield after startup failure.")

        assert "journal_scheduler_started" in calls
        assert "recovery_start_failed" in calls
        assert "journal_scheduler_stopped" in calls
        assert "database_closed" in calls
        assert calls.index("journal_scheduler_stopped") < calls.index(
            "database_closed"
        )

        assert len(journals) == 1
        with pytest.raises(sqlite3.ProgrammingError):
            journals[0]._connection.execute("SELECT 1")

        assert not hasattr(api.app.state, "journal")

    asyncio.run(run_test())


def test_api_lifespan_clears_runtime_reference_when_close_fails(monkeypatch):
    calls = []
    journals = []

    class FailingRuntime:
        def close(self):
            calls.append("runtime_close_attempted")
            raise RuntimeError("simulated runtime close failure")

    runtime = FailingRuntime()

    monkeypatch.setattr(api.store, "connect_mongodb", lambda: False)
    monkeypatch.setattr(
        api.store,
        "close_mongodb",
        lambda: calls.append("database_closed"),
    )
    monkeypatch.setattr(
        api.firebase_store,
        "initialize_firebase",
        lambda: True,
    )
    monkeypatch.setattr(
        api,
        "build_model_runtime",
        lambda config_path: runtime,
    )

    async def run_test():
        async def wait_for_stop(stop_event):
            await stop_event.wait()
            calls.append("journal_scheduler_stopped")

        def start_journal(*, journal, reconcile):
            journals.append(journal)
            stop_event = asyncio.Event()
            task = asyncio.create_task(wait_for_stop(stop_event))
            return stop_event, [task]

        monkeypatch.setattr(
            api.scheduler,
            "start_journal_reconciliation_scheduler",
            start_journal,
        )

        with pytest.raises(
            RuntimeError,
            match="simulated runtime close failure",
        ):
            async with api.lifespan(api.app):
                assert api.app.state.model_runtime is runtime

        assert "runtime_close_attempted" in calls
        assert "journal_scheduler_stopped" in calls
        assert "database_closed" in calls
        assert api.app.state.model_runtime is None
        assert not hasattr(api.app.state, "journal")

        assert len(journals) == 1
        with pytest.raises(sqlite3.ProgrammingError):
            journals[0]._connection.execute("SELECT 1")

    asyncio.run(run_test())

def test_journal_scheduler_recovers_expired_execution_without_resolver(tmp_path):
    async def run_test():
        journal = ExecutionJournal(
            str(tmp_path / "expired-execution.sqlite3")
        )
        stop_event = asyncio.Event()

        call = ToolCall(
            id="expired-call",
            name="workspace_write",
            arguments={"path": "expired.txt", "content": "hello"},
        )
        identity = ExecutionIdentity.from_tool_call(
            trace_id="expired-trace",
            iteration=0,
            call_index=0,
            call=call,
        )

        try:
            journal.claim(identity)
            _journal_transition(
                journal, identity, ExecutionState.AUTHORIZED_INTENT
            )
            _journal_transition(
                journal, identity, ExecutionState.DISPATCHED
            )
            _journal_transition(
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

            async def stop_after_recovery():
                for _ in range(100):
                    record = await asyncio.to_thread(journal.get, identity)
                    if record.state is ExecutionState.OUTCOME_UNKNOWN:
                        stop_event.set()
                        return
                    await asyncio.sleep(0.02)
                raise AssertionError("Expired execution lease was not recovered.")

            monitor = asyncio.create_task(stop_after_recovery())
            try:
                await asyncio.wait_for(
                    journal_reconcile_loop(
                        journal=journal,
                        interval_seconds=60,
                        stop_event=stop_event,
                        reconcile=None,
                    ),
                    timeout=3,
                )
                await asyncio.wait_for(monitor, timeout=3)
            finally:
                stop_event.set()
                if not monitor.done():
                    monitor.cancel()
                    await asyncio.gather(monitor, return_exceptions=True)

            record = journal.get(identity)
            assert record.state is ExecutionState.OUTCOME_UNKNOWN
            assert record.side_effect_possible is True
            assert record.lease_owner is None
            assert record.lease_kind is None
        finally:
            stop_event.set()
            journal.close()

    asyncio.run(run_test())
