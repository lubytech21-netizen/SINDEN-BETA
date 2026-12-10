"""Fenced lifecycle adapter for one journaled tool execution."""

from sinden.agent.orchestration.identity import ExecutionIdentity
from sinden.agent.orchestration.journal import (
    ExecutionJournal,
    ExecutionJournalRecord,
    ExecutionState,
    InvalidExecutionTransition,
)

_UNSET = object()


class ExecutionJournalLifecycle:
    """Apply trusted, fenced state transitions for one execution."""

    def __init__(
        self,
        journal: ExecutionJournal,
        identity: ExecutionIdentity,
        *,
        owner: str,
        fence_token: int,
    ) -> None:
        if not isinstance(journal, ExecutionJournal):
            raise TypeError("journal must be an ExecutionJournal.")
        if not isinstance(identity, ExecutionIdentity):
            raise TypeError("identity must be an ExecutionIdentity.")
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("owner must be a non-empty string.")
        if (
            isinstance(fence_token, bool)
            or not isinstance(fence_token, int)
            or fence_token < 1
        ):
            raise ValueError("fence_token must be a positive integer.")

        record = journal.get(identity)
        if record is None:
            raise KeyError("Execution identity has not been claimed.")

        if (
            record.identity != identity
            or record.state is not ExecutionState.CLAIMED
            or record.lease_kind != "execution"
            or record.lease_owner != owner.strip()
            or record.fence_token != fence_token
        ):
            raise InvalidExecutionTransition(
                "Lifecycle does not own the active execution lease."
            )

        self._journal = journal
        self._identity = identity
        self._owner = owner.strip()
        self._fence_token = fence_token

    def _transition(
        self,
        target: ExecutionState,
        *,
        result=_UNSET,
        note=_UNSET,
    ) -> ExecutionJournalRecord:
        kwargs = {}
        if result is not _UNSET:
            kwargs["result"] = result
        if note is not _UNSET:
            kwargs["note"] = note

        return self._journal.transition(
            self._identity,
            target,
            owner=self._owner,
            fence_token=self._fence_token,
            **kwargs,
        )

    def mark_authorized(self) -> ExecutionJournalRecord:
        return self._transition(ExecutionState.AUTHORIZED_INTENT)

    def mark_dispatched(self) -> ExecutionJournalRecord:
        return self._transition(ExecutionState.DISPATCHED)

    def mark_executing(self) -> ExecutionJournalRecord:
        return self._transition(ExecutionState.EXECUTING)

    def mark_completed(self, result=None) -> ExecutionJournalRecord:
        return self._transition(
            ExecutionState.COMPLETED,
            result=result,
        )

    def mark_denied(self, note: str) -> ExecutionJournalRecord:
        if not isinstance(note, str) or not note.strip():
            raise ValueError("note must be a non-empty string.")
        return self._transition(
            ExecutionState.DENIED,
            note=note.strip(),
        )

    def mark_uncertain(self, note: str) -> ExecutionJournalRecord:
        if not isinstance(note, str) or not note.strip():
            raise ValueError("note must be a non-empty string.")
        return self._transition(
            ExecutionState.OUTCOME_UNKNOWN,
            note=note.strip(),
        )
