import asyncio
import logging
from uuid import uuid4
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from . import registry

from sinden.agent.orchestration.journal import ExecutionJournal, ExecutionState
from sinden.agent.orchestration.reconciler import (
    ExecutionReconciler,
    ReconciliationDecision,
)

DEFAULT_JOURNAL_RECONCILE_INTERVAL_SECONDS = 30
DEFAULT_RECONCILIATION_LEASE_SECONDS = 60

logger = logging.getLogger(__name__)

DEFAULT_RECOVERY_INTERVAL_SECONDS = 15
DEFAULT_HEARTBEAT_TIMEOUT_SECONDS = (
    registry.DEFAULT_NODE_HEARTBEAT_TIMEOUT_SECONDS
)


def _validate_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


async def recovery_loop(
    interval_seconds: int = DEFAULT_RECOVERY_INTERVAL_SECONDS,
    heartbeat_timeout_seconds: int = DEFAULT_HEARTBEAT_TIMEOUT_SECONDS,
    stop_event: asyncio.Event | None = None,
    recover: Callable = registry.recover_expired_tasks,
    mark_stale: Callable = registry.mark_stale_nodes,
) -> None:
    """Periodically recover expired tasks and mark stale nodes offline."""
    _validate_positive_integer(interval_seconds, "interval_seconds")
    _validate_positive_integer(
        heartbeat_timeout_seconds,
        "heartbeat_timeout_seconds",
    )

    stop_event = stop_event or asyncio.Event()

    while not stop_event.is_set():
        try:
            task_result = await asyncio.to_thread(recover)
        except Exception:
            task_result = "error"
            logger.exception("Expired task recovery failed.")

        try:
            node_result = await asyncio.to_thread(
                mark_stale,
                heartbeat_timeout_seconds,
            )
        except Exception:
            node_result = "error"
            logger.exception("Stale node detection failed.")

        logger.info(
            "Distributed recovery cycle completed: "
            "tasks=%s nodes_offline=%s",
            task_result,
            node_result,
        )

        try:
            await asyncio.wait_for(
                stop_event.wait(),
                timeout=interval_seconds,
            )
        except asyncio.TimeoutError:
            pass


async def journal_reconcile_loop(
    journal: ExecutionJournal,
    interval_seconds: int = DEFAULT_JOURNAL_RECONCILE_INTERVAL_SECONDS,
    stop_event: asyncio.Event | None = None,
    reconcile: Callable | None = None,
) -> None:
    """Reconcile uncertain outcomes without re-executing original tools."""
    _validate_positive_integer(interval_seconds, "interval_seconds")
    stop_event = stop_event or asyncio.Event()

    if reconcile is not None and not isinstance(
        reconcile, ExecutionReconciler
    ):
        raise TypeError(
            "reconcile must be a configured ExecutionReconciler instance."
        )
    if reconcile is None:
        logger.warning(
            "Evidence reconciliation unavailable; expired execution "
            "leases will still be recovered."
        )

    # Unique per scheduler instance. The journal fence remains authoritative.
    owner = f"journal-reconciler:{uuid4().hex}"

    while not stop_event.is_set():
        try:
            recovered = await asyncio.to_thread(
                journal.recover_expired_execution_leases
            )
            if recovered:
                logger.warning(
                    "Recovered %d expired execution lease(s) as OUTCOME_UNKNOWN.",
                    len(recovered),
                )

            pending = (
                await asyncio.to_thread(journal.pending_outcome_unknown)
                if reconcile is not None
                else ()
            )
            resolved = 0
            acquired_count = 0

            for candidate in pending:
                if stop_event.is_set():
                    break

                lease_acquired = False
                resolution_committed = False
                lease_record = None

                try:
                    lease_record, lease_acquired = await asyncio.to_thread(
                        journal.acquire_reconciliation_lease,
                        candidate.identity,
                        owner,
                        ttl_seconds=DEFAULT_RECONCILIATION_LEASE_SECONDS,
                    )

                    if not lease_acquired:
                        continue

                    acquired_count += 1
                    fence_token = lease_record.fence_token

                    # The callback must inspect evidence only. It must not
                    # dispatch or repeat the original tool operation.
                    decision = await asyncio.to_thread(
                        reconcile.reconcile,
                        lease_record,
                    )

                    if decision is None:
                        continue

                    if not isinstance(decision, ReconciliationDecision):
                        raise TypeError(
                            "ExecutionReconciler must return "
                            "ReconciliationDecision or None."
                        )

                    if (
                        decision.identity != candidate.identity
                        or decision.evidence.identity != candidate.identity
                    ):
                        raise ValueError(
                            "Reconciliation decision identity mismatch."
                        )

                    await asyncio.to_thread(
                        journal.resolve_outcome_unknown,
                        candidate.identity,
                        decision.state,
                        owner=owner,
                        fence_token=fence_token,
                        result=decision.result,
                        note=decision.note,
                    )
                    resolution_committed = True
                    resolved += 1

                except Exception:
                    logger.exception(
                        "Reconcile failed for %s",
                        candidate.identity,
                    )

                finally:
                    if lease_acquired and not resolution_committed:
                        try:
                            await asyncio.to_thread(
                                journal.release_reconciliation_lease,
                                candidate.identity,
                                owner,
                                lease_record.fence_token,
                            )
                        except Exception:
                            # Expiry or takeover may have invalidated this
                            # worker's fence. Never clear another worker's lease.
                            logger.warning(
                                "Could not release reconciliation lease "
                                "for %s; it may have expired or been fenced.",
                                candidate.identity,
                                exc_info=True,
                            )

            logger.info(
                "Journal reconcile: pending=%d acquired=%d resolved=%d",
                len(pending),
                acquired_count,
                resolved,
            )

        except Exception:
            logger.exception("Journal reconcile cycle failed.")

        try:
            await asyncio.wait_for(
                stop_event.wait(),
                timeout=interval_seconds,
            )
        except asyncio.TimeoutError:
            pass


def start_recovery_scheduler(
    interval_seconds: int = DEFAULT_RECOVERY_INTERVAL_SECONDS,
    journal: ExecutionJournal | None = None,
    journal_interval_seconds: int = DEFAULT_JOURNAL_RECONCILE_INTERVAL_SECONDS,
    reconcile: Callable | None = None,
) -> tuple[asyncio.Event, list[asyncio.Task]]:
    _validate_positive_integer(interval_seconds, "interval_seconds")
    if journal is not None:
        _validate_positive_integer(
            journal_interval_seconds, "journal_interval_seconds"
        )
    stop_event = asyncio.Event()
    tasks: list[asyncio.Task] = []
    tasks.append(asyncio.create_task(
        recovery_loop(interval_seconds=interval_seconds, stop_event=stop_event),
        name="sinden-distributed-recovery",
    ))
    if journal is not None:
        tasks.append(asyncio.create_task(
            journal_reconcile_loop(journal=journal, interval_seconds=journal_interval_seconds,
                                   stop_event=stop_event, reconcile=reconcile),
            name="sinden-journal-reconcile",
        ))
    return stop_event, tasks


def start_journal_reconciliation_scheduler(
    *,
    journal: ExecutionJournal,
    interval_seconds: int = DEFAULT_JOURNAL_RECONCILE_INTERVAL_SECONDS,
    reconcile: Callable | None = None,
) -> tuple[asyncio.Event, list[asyncio.Task]]:
    """Start local SQLite journal reconciliation independently of MongoDB."""
    _validate_positive_integer(interval_seconds, "interval_seconds")
    if not isinstance(journal, ExecutionJournal):
        raise TypeError("journal must be an ExecutionJournal instance.")

    stop_event = asyncio.Event()
    task = asyncio.create_task(
        journal_reconcile_loop(
            journal=journal,
            interval_seconds=interval_seconds,
            stop_event=stop_event,
            reconcile=reconcile,
        ),
        name="sinden-journal-reconcile",
    )
    return stop_event, [task]
