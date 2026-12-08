import asyncio
import logging
from collections.abc import Callable

from . import registry

from src.sinden.agent.orchestration.journal import ExecutionJournal

DEFAULT_JOURNAL_RECONCILE_INTERVAL_SECONDS = 30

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
    _validate_positive_integer(interval_seconds, "interval_seconds")
    stop_event = stop_event or asyncio.Event()
    if reconcile is None:
        logger.warning("Journal reconciliation disabled: no reconcile callable.")
        return
    while not stop_event.is_set():
        try:
            pending = await asyncio.to_thread(journal.pending_outcome_unknown)
            resolved = 0
            for record in pending:
                try:
                    new_state = await asyncio.to_thread(reconcile, record)
                except Exception:
                    logger.exception("Reconcile failed for %s", record.identity)
                    continue
                if new_state is None:
                    continue
                await asyncio.to_thread(journal.update_state, record.identity, new_state)
                resolved += 1
            logger.info("Journal reconcile: pending=%d resolved=%d", len(pending), resolved)
        except Exception:
            logger.exception("Journal reconcile cycle failed.")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
        except asyncio.TimeoutError:
            pass


def start_recovery_scheduler(
    interval_seconds: int = DEFAULT_RECOVERY_INTERVAL_SECONDS,
    journal: ExecutionJournal | None = None,
    journal_interval_seconds: int = DEFAULT_JOURNAL_RECONCILE_INTERVAL_SECONDS,
    reconcile: Callable | None = None,
) -> tuple[asyncio.Event, list[asyncio.Task]]:
    _validate_positive_integer(interval_seconds, "interval_seconds")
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
