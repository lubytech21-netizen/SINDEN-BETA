"""Concrete bridge from orchestration to the trusted tool dispatcher."""

from sinden.llm.interface import ToolCall, ToolDefinition
from sinden.runtime import ExecutionContext
from sinden.tools import ToolDispatcher, ToolDispatchResult

from .identity import ExecutionIdentity
from .journal import (
    ExecutionJournal,
    ExecutionState,
)
from .lifecycle import ExecutionJournalLifecycle
from .protocol import ToolOutcome, ToolOutcomeStatus


class DispatcherSecurityPipeline:
    """Execute one orchestration call through a fenced journal lifecycle."""

    def __init__(
        self,
        dispatcher: ToolDispatcher,
        *,
        journal: ExecutionJournal | None = None,
        owner: str | None = None,
    ) -> None:
        if not isinstance(dispatcher, ToolDispatcher):
            raise TypeError("dispatcher must be a ToolDispatcher.")
        if journal is not None and not isinstance(journal, ExecutionJournal):
            raise TypeError("journal must be an ExecutionJournal or None.")
        if journal is not None and (
            not isinstance(owner, str) or not owner.strip()
        ):
            raise ValueError("owner is required when journal is enabled.")
        if journal is None and owner is not None:
            raise ValueError("owner cannot be supplied without a journal.")

        self.dispatcher = dispatcher
        self.journal = journal
        self.owner = owner.strip() if owner is not None else None

    @staticmethod
    def _common(call, call_index, audit_id=None):
        return {
            "call_id": call.id,
            "tool_name": call.name,
            "audit_id": audit_id,
            "call_index": call_index,
        }

    def _outcome_from_record(self, call, call_index, record, audit_id=None):
        common = self._common(call, call_index, audit_id)

        if record.state is ExecutionState.COMPLETED:
            return ToolOutcome(
                **common,
                status=ToolOutcomeStatus.COMPLETED,
                output=record.result,
            )

        if record.state is ExecutionState.DENIED:
            return ToolOutcome(
                **common,
                status=ToolOutcomeStatus.DENIED,
                error=record.note or "Execution was denied.",
                reason_code="tool_execution_denied",
            )

        if record.state is ExecutionState.FAILED:
            return ToolOutcome(
                **common,
                status=ToolOutcomeStatus.FAILED,
                output=record.result,
                error=record.note or "Execution failed.",
                reason_code="execution_failed",
            )

        if record.state is ExecutionState.REJECTED_AFTER_EFFECT:
            return ToolOutcome(
                **common,
                status=ToolOutcomeStatus.FAILED,
                output=record.result,
                error=(
                    record.note
                    or "Execution was rejected after an effect."
                ),
                reason_code="execution_rejected_after_effect",
            )

        return ToolOutcome(
            **common,
            status=ToolOutcomeStatus.OUTCOME_UNKNOWN,
            error=(
                record.note
                or f"Execution ended in journal state {record.state.value!r}."
            ),
            reason_code="execution_outcome_uncertain",
        )

    def _finalize_interrupted(
        self,
        identity,
        lifecycle,
        call,
        call_index,
        *,
        audit_id=None,
        error,
    ):
        record = self.journal.get(identity)

        if record is None:
            return ToolOutcome(
                **self._common(call, call_index, audit_id),
                status=ToolOutcomeStatus.OUTCOME_UNKNOWN,
                error=f"Journal record disappeared: {error}",
                reason_code="execution_journal_missing",
            )

        if record.state in {
            ExecutionState.CLAIMED,
            ExecutionState.AUTHORIZED_INTENT,
        }:
            try:
                lifecycle.mark_denied(
                    f"Execution stopped before dispatch: {error}"
                )
            except Exception:
                pass

        elif record.state in {
            ExecutionState.DISPATCHED,
            ExecutionState.EXECUTING,
        }:
            try:
                lifecycle.mark_uncertain(
                    f"Execution interrupted after dispatch boundary: {error}"
                )
            except Exception:
                pass

        latest = self.journal.get(identity)
        if latest is None:
            return ToolOutcome(
                **self._common(call, call_index, audit_id),
                status=ToolOutcomeStatus.OUTCOME_UNKNOWN,
                error="Journal record unavailable after interruption.",
                reason_code="execution_journal_missing",
            )

        return self._outcome_from_record(
            call, call_index, latest, audit_id
        )

    def execute_once(
        self,
        call: ToolCall,
        *,
        offered_tools: tuple[ToolDefinition, ...],
        context: ExecutionContext,
        iteration: int,
        call_index: int,
        approval_id: str | None = None,
    ) -> ToolOutcome:
        if not isinstance(call, ToolCall):
            raise TypeError("call must be a ToolCall.")
        if not isinstance(context, ExecutionContext):
            raise TypeError("context must be an ExecutionContext.")
        if context.trace_id.strip() == "":
            raise ValueError("ExecutionContext trace_id is required.")
        if (
            isinstance(iteration, bool)
            or not isinstance(iteration, int)
            or iteration < 0
        ):
            raise ValueError("iteration must be a non-negative integer.")
        if (
            isinstance(call_index, bool)
            or not isinstance(call_index, int)
            or call_index < 0
        ):
            raise ValueError("call_index must be a non-negative integer.")
        if approval_id is not None and (
            not isinstance(approval_id, str) or not approval_id.strip()
        ):
            raise ValueError("approval_id must be a non-empty string.")

        lifecycle = None

        if self.journal is not None:
            identity = ExecutionIdentity.from_tool_call(
                trace_id=context.trace_id,
                iteration=iteration,
                call_index=call_index,
                call=call,
            )

            record, created = self.journal.claim_once(identity)

            # A previously claimed position is never dispatched again.
            if not created:
                return ToolOutcome(
                    **self._common(call, call_index),
                    status=ToolOutcomeStatus.DENIED,
                    error=(
                        "Execution identity already exists; "
                        "automatic replay is prohibited."
                    ),
                    reason_code="duplicate_execution_claim",
                )

            remaining = context.remaining_seconds()
            ttl_seconds = max(30.0, float(remaining) + 30.0)

            record, acquired = self.journal.acquire_execution_lease(
                identity,
                self.owner,
                ttl_seconds=ttl_seconds,
            )

            if not acquired:
                return ToolOutcome(
                    **self._common(call, call_index),
                    status=ToolOutcomeStatus.DENIED,
                    error="Execution lease could not be acquired.",
                    reason_code="execution_lease_not_acquired",
                )

            lifecycle = ExecutionJournalLifecycle(
                self.journal,
                identity,
                owner=self.owner,
                fence_token=record.fence_token,
            )

        try:
            dispatch_kwargs = {
                "offered_tools": tuple(offered_tools),
                "requester_id": context.requester_id,
                "scope": context.scope,
                "approval_id": approval_id,
                "agent_id": context.agent_id,
            }
            if lifecycle is not None:
                dispatch_kwargs["lifecycle"] = lifecycle

            result = self.dispatcher.dispatch(call, **dispatch_kwargs)

            if not isinstance(result, ToolDispatchResult):
                raise TypeError(
                    "ToolDispatcher returned an invalid result."
                )

            if result.call_id != call.id or result.tool_name != call.name:
                raise ValueError(
                    "ToolDispatcher result identity does not match ToolCall."
                )

        except Exception as exc:
            if self.journal is not None:
                return self._finalize_interrupted(
                    identity,
                    lifecycle,
                    call,
                    call_index,
                    error=f"{type(exc).__name__}: {exc}",
                )
            raise

        if self.journal is not None:
            record = self.journal.get(identity)

            if record is None:
                return ToolOutcome(
                    **self._common(call, call_index, result.audit_id),
                    status=ToolOutcomeStatus.OUTCOME_UNKNOWN,
                    error="Execution journal record disappeared.",
                    reason_code="execution_journal_missing",
                )

            # The durable journal is authoritative, including when an
            # audit write fails after the handler has completed.
            if record.state in {
                ExecutionState.COMPLETED,
                ExecutionState.DENIED,
                ExecutionState.OUTCOME_UNKNOWN,
            }:
                return self._outcome_from_record(
                    call, call_index, record, result.audit_id
                )

            return self._finalize_interrupted(
                identity,
                lifecycle,
                call,
                call_index,
                audit_id=result.audit_id,
                error=(
                    f"Dispatcher returned {result.status!r} while journal "
                    f"remained in {record.state.value!r}."
                ),
            )

        common = self._common(call, call_index, result.audit_id)

        if result.status == "completed":
            return ToolOutcome(
                **common,
                status=ToolOutcomeStatus.COMPLETED,
                output=result.output,
            )

        if result.status == "denied":
            return ToolOutcome(
                **common,
                status=ToolOutcomeStatus.DENIED,
                error=result.error,
                reason_code="tool_dispatch_denied",
            )

        if result.status == "failed":
            return ToolOutcome(
                **common,
                status=ToolOutcomeStatus.OUTCOME_UNKNOWN,
                error=(
                    result.error
                    or "Tool handler failed; side-effect status is unknown."
                ),
                reason_code="handler_execution_uncertain",
            )

        return ToolOutcome(
            **common,
            status=ToolOutcomeStatus.OUTCOME_UNKNOWN,
            error=f"Unsupported ToolDispatchResult status: {result.status!r}",
            reason_code="unknown_dispatch_status",
        )
