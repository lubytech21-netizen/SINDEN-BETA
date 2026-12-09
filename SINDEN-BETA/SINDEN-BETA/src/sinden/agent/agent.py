"""SINDEN's provider-independent agent orchestrator."""

from copy import deepcopy
from typing import Any, Callable
from uuid import uuid4

from ..cognition.context import ContextManager
from ..cognition.planner import Planner
from ..kernel.budget import BudgetLimits
from ..kernel.loop import KernelLoop, StepResult
from ..kernel.state import TaskStatus
from ..llm.interface import ModelRequest, ModelResponse
from ..llm.router import ModelRouter
from ..memory.episodic import EpisodicMemory
from ..memory.working import WorkingMemory
from .result import AgentResult
from .orchestration.factory import (
    OrchestrationRuntimeFactory,
    TrustedRunIdentity,
)
from .orchestration.protocol import OrchestrationStatus


def _estimate_text_tokens(value: Any) -> int:
    """Rough character-based estimate, not a tokenizer measurement."""
    if value is None:
        return 0
    text = value if isinstance(value, str) else str(value)
    return (len(text) + 3) // 4


def _estimate_message_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(
        4 + _estimate_text_tokens(message.get("content"))
        for message in messages
    )


class SindenAgent:
    """Coordinates planning, memory, model routing, and kernel execution."""

    def __init__(
        self,
        *,
        router: ModelRouter | None = None,
        planner: Planner | None = None,
        context_manager: ContextManager | None = None,
        working_memory: WorkingMemory | None = None,
        episodic_memory: EpisodicMemory | None = None,
        kernel: KernelLoop | None = None,
        orchestration_factory: OrchestrationRuntimeFactory | None = None,
    ) -> None:
        if (
            orchestration_factory is not None
            and not isinstance(
                orchestration_factory, OrchestrationRuntimeFactory
            )
        ):
            raise TypeError(
                "orchestration_factory must be an "
                "OrchestrationRuntimeFactory or None."
            )

        self.router = router
        self.planner = planner or Planner()
        self.context_manager = context_manager or ContextManager()
        self.working_memory = working_memory or WorkingMemory()
        self.episodic_memory = episodic_memory or EpisodicMemory()
        self.kernel = kernel or KernelLoop()
        self.orchestration_factory = orchestration_factory

    def run(
        self,
        goal: str,
        *,
        session_id: str | None = None,
        scope: str = "project",
        system_prompt: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        preferred_model: str | None = None,
        local_only: bool = False,
        budget_limits: BudgetLimits | None = None,
        cancel_check: Callable[[], bool] | None = None,
        approval_id: str | None = None,
        trusted_identity: TrustedRunIdentity | None = None,
    ) -> AgentResult:
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("goal must be a non-empty string.")
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("scope must be a non-empty string.")
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string or None.")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1.")
        if not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2.")

        goal = goal.strip()
        scope = scope.strip()
        if session_id is None:
            session_id = str(uuid4())
        elif not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")

        plan = self.planner.plan(goal, scope=scope)

        conversation = self.working_memory.get(
            session_id, "messages", []
        )
        if not isinstance(conversation, list):
            raise TypeError("Working-memory messages must be a list.")

        conversation = deepcopy(conversation)
        conversation.append({"role": "user", "content": goal})
        self.working_memory.set(session_id, "messages", conversation)

        request_messages: list[dict[str, Any]] = []
        if system_prompt:
            request_messages.append({
                "role": "system",
                "content": system_prompt,
            })
        request_messages.extend(conversation)

        prepared_messages = self.context_manager.prepare(request_messages)
        estimated_input_tokens = _estimate_message_tokens(prepared_messages)
        required_context = estimated_input_tokens + max_tokens

        self.episodic_memory.append(
            session_id,
            "request_received",
            {
                "goal": goal,
                "scope": scope,
                "estimated_input_tokens": estimated_input_tokens,
            },
        )

        response_holder: list[ModelResponse | None] = [None]
        usage_holder = [0]
        orchestration_holder = [None]

        runtime = None

        if trusted_identity is not None and not isinstance(
            trusted_identity, TrustedRunIdentity
        ):
            raise TypeError(
                "trusted_identity must be a TrustedRunIdentity or None."
            )

        if self.orchestration_factory is not None and self.router is not None:
            if trusted_identity is None:
                raise PermissionError(
                    "Trusted per-run identity is required for secured orchestration."
                )

            if trusted_identity.scope.name != scope:
                raise PermissionError(
                    "Requested scope does not match the trusted execution scope."
                )

            runtime = self.orchestration_factory.create(
                self.router,
                session_id,
                identity=trusted_identity,
                budget_limits=budget_limits,
            )

        def execute_model(task: Any) -> StepResult:
            if runtime is not None:
                state = runtime.coordinator.run(
                    prepared_messages,
                    context=runtime.context,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    preferred_model=preferred_model,
                    local_only=local_only,
                    min_context_tokens=required_context,
                    approval_id=approval_id,
                )
                orchestration_holder[0] = state
                response_holder[0] = state.final_response
                usage_holder[0] = state.token_usage

                terminal_status = {
                    OrchestrationStatus.SUCCEEDED: TaskStatus.SUCCEEDED,
                    OrchestrationStatus.WAITING_APPROVAL: TaskStatus.WAITING,
                    OrchestrationStatus.CANCELLED: TaskStatus.CANCELLED,
                }.get(state.status, TaskStatus.FAILED)

                response_data = None
                if state.final_response is not None:
                    response_data = {
                        "text": state.final_response.text,
                        "model_id": state.final_response.model_id,
                        "provider": state.final_response.provider,
                    }

                return StepResult(
                    done=True,
                    terminal_status=terminal_status,
                    tokens_used=state.token_usage,
                    output={
                        "orchestration_status": state.status.value,
                        "iterations": state.iteration,
                        "tool_call_count": state.tool_call_count,
                        "pending_approval_id": state.pending_approval_id,
                        "response": response_data,
                        "tool_outcomes": [
                            outcome.to_dict()
                            for outcome in state.tool_outcomes
                        ],
                    },
                )

            if self.router is None:
                raise RuntimeError(
                    "No model router configured. Register a native or "
                    "local model before requesting generative execution."
                )

            request = ModelRequest(
                messages=tuple(prepared_messages),
                max_tokens=max_tokens,
                temperature=temperature,
                metadata={
                    "session_id": session_id,
                    "task_id": task.task_id,
                    "scope": scope,
                    "plan": plan.to_dict(),
                    "estimated_input_tokens": estimated_input_tokens,
                },
            )

            response = self.router.generate(
                request,
                preferred_model=preferred_model,
                local_only=local_only,
                min_context_tokens=required_context,
            )
            response_holder[0] = response

            input_used = (
                response.input_tokens
                if response.input_tokens is not None
                else estimated_input_tokens
            )
            output_used = (
                response.output_tokens
                if response.output_tokens is not None
                else _estimate_text_tokens(response.text)
            )
            total_used = input_used + output_used
            usage_holder[0] = total_used

            return StepResult(
                done=True,
                output={
                    "text": response.text,
                    "model_id": response.model_id,
                    "provider": response.provider,
                },
                tokens_used=total_used,
            )

        kernel_cancel_check = cancel_check
        if runtime is not None and cancel_check is not None:
            def kernel_cancel_check() -> bool:
                should_cancel = cancel_check()
                if should_cancel:
                    runtime.context.cancellation.cancel(
                        "cancel_check_requested"
                    )
                return should_cancel

        task = self.kernel.run(
            goal,
            execute_model,
            budget_limits=budget_limits,
            cancel_check=kernel_cancel_check,
            execution_context=runtime.context if runtime is not None else None,
        )

        successful_response = (
            response_holder[0]
            if task.status == TaskStatus.SUCCEEDED
            else None
        )

        if successful_response is not None:
            conversation.append({
                "role": "assistant",
                "content": successful_response.text,
            })
            self.working_memory.set(session_id, "messages", conversation)
            event_kind = "task_succeeded"
        elif task.status == TaskStatus.CANCELLED:
            event_kind = "task_cancelled"
        elif task.status == TaskStatus.WAITING:
            event_kind = "task_waiting"
        else:
            event_kind = "task_failed"

        self.episodic_memory.append(
            session_id,
            event_kind,
            {
                "task_id": task.task_id,
                "status": task.status.value,
                "error": task.error,
                "token_usage": usage_holder[0],
            },
        )

        state = orchestration_holder[0]

        return AgentResult(
            session_id=session_id,
            task=task,
            plan=plan,
            response=successful_response,
            token_usage=usage_holder[0],
            orchestration_status=state.status if state is not None else None,
            execution_trace=state.trace if state is not None else None,
            tool_outcomes=(
                tuple(state.tool_outcomes) if state is not None else ()
            ),
            iterations=state.iteration if state is not None else 0,
        )
