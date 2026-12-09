"""Trusted per-run composition for SINDEN tool orchestration."""

from dataclasses import dataclass
from typing import Callable
from uuid import uuid4

from sinden.kernel.budget import BudgetLimits
from sinden.runtime import ExecutionContext
from sinden.security.scope import ExecutionScope
from sinden.tools import ToolDispatcher, ToolRegistry

from .coordinator import ToolCycleCoordinator
from .journal import ExecutionJournal, default_journal_path
from .limits import OrchestrationLimits
from .security_pipeline import DispatcherSecurityPipeline
from .sequential import SequentialToolExecutor
from .trace import ExecutionTrace


@dataclass(frozen=True)
class TrustedRunIdentity:
    """Trusted identity supplied by the application runtime for one run."""

    requester_id: str
    agent_id: str
    scope: ExecutionScope

    def __post_init__(self) -> None:
        for field_name in ("requester_id", "agent_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")

        if not isinstance(self.scope, ExecutionScope):
            raise TypeError("scope must be an ExecutionScope.")
        if not isinstance(self.scope.name, str) or not self.scope.name.strip():
            raise ValueError("scope.name must be a non-empty string.")


ContextProvider = Callable[
    [str, str, TrustedRunIdentity],
    ExecutionContext,
]


@dataclass(frozen=True)
class OrchestrationRuntime:
    """Fresh coordinator and trusted context for one agent run."""

    coordinator: ToolCycleCoordinator
    context: ExecutionContext


class OrchestrationRuntimeFactory:
    """Compose orchestration around a persistent fenced execution journal."""

    def __init__(
        self,
        *,
        dispatcher: ToolDispatcher,
        registry: ToolRegistry,
        context_provider: ContextProvider,
        limits: OrchestrationLimits | None = None,
        journal: ExecutionJournal | None = None,
        journal_path: str | None = None,
    ) -> None:
        if not isinstance(dispatcher, ToolDispatcher):
            raise TypeError("dispatcher must be a ToolDispatcher.")
        if not isinstance(registry, ToolRegistry):
            raise TypeError("registry must be a ToolRegistry.")
        if dispatcher.registry is not registry:
            raise ValueError(
                "Dispatcher and coordinator must share the same ToolRegistry."
            )
        if not callable(context_provider):
            raise TypeError("context_provider must be callable.")
        if journal is not None and not isinstance(journal, ExecutionJournal):
            raise TypeError("journal must be an ExecutionJournal or None.")
        if journal is not None and journal_path is not None:
            raise ValueError("Pass journal or journal_path, not both.")
        if journal_path is not None and (
            not isinstance(journal_path, str) or not journal_path.strip()
        ):
            raise ValueError("journal_path must be a non-empty string.")

        self.dispatcher = dispatcher
        self.registry = registry
        self.context_provider = context_provider
        self.limits = limits or OrchestrationLimits()

        if not isinstance(self.limits, OrchestrationLimits):
            raise TypeError("limits must be OrchestrationLimits.")

        self._owns_journal = journal is None
        self.journal = (
            journal
            if journal is not None
            else ExecutionJournal(journal_path or default_journal_path())
        )
        self._journal_owner = f"sinden-execution-{uuid4()}"

    def close(self) -> None:
        """Close only a journal created and owned by this factory."""
        if self._owns_journal:
            self.journal.close()
            self._owns_journal = False

    def create(
        self,
        router,
        session_id: str,
        *,
        identity: TrustedRunIdentity,
        budget_limits: BudgetLimits | None = None,
    ) -> OrchestrationRuntime:
        if not callable(getattr(router, "generate", None)):
            raise TypeError("router must implement generate().")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")
        if not isinstance(identity, TrustedRunIdentity):
            raise TypeError("identity must be a TrustedRunIdentity.")
        if budget_limits is not None and not isinstance(
            budget_limits, BudgetLimits
        ):
            raise TypeError("budget_limits must be BudgetLimits or None.")

        trace_id = str(uuid4())
        context = self.context_provider(trace_id, session_id, identity)

        if not isinstance(context, ExecutionContext):
            raise TypeError("context_provider must return ExecutionContext.")
        if context.trace_id != trace_id:
            raise ValueError("Context provider returned a mismatched trace_id.")
        if context.session_id != session_id:
            raise ValueError("Context provider returned a mismatched session_id.")
        if context.task_id is not None:
            raise ValueError("Context provider must return an unbound context.")
        if context.requester_id != identity.requester_id:
            raise ValueError("Context provider returned a mismatched requester_id.")
        if context.agent_id != identity.agent_id:
            raise ValueError("Context provider returned a mismatched agent_id.")
        if context.scope != identity.scope:
            raise ValueError("Context provider returned a mismatched scope.")

        max_tokens = self.limits.max_tokens
        if context.max_tokens is not None:
            max_tokens = min(max_tokens, context.max_tokens)

        max_iterations = min(
            self.limits.max_model_iterations,
            context.max_steps,
        )

        if budget_limits is not None:
            if budget_limits.max_tokens is not None:
                max_tokens = min(max_tokens, budget_limits.max_tokens)
            max_iterations = min(max_iterations, budget_limits.max_steps)

        run_limits = OrchestrationLimits(
            max_model_iterations=max_iterations,
            max_tool_calls=self.limits.max_tool_calls,
            max_tokens=max_tokens,
            max_replans=self.limits.max_replans,
        )

        trace = ExecutionTrace(trace_id, session_id=session_id)
        pipeline = DispatcherSecurityPipeline(
            self.dispatcher,
            journal=self.journal,
            owner=self._journal_owner,
        )
        executor = SequentialToolExecutor(pipeline, trace)
        coordinator = ToolCycleCoordinator(
            router,
            self.registry,
            executor,
            limits=run_limits,
        )

        return OrchestrationRuntime(
            coordinator=coordinator,
            context=context,
        )
