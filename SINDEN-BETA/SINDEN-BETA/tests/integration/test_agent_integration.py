from sinden.agent import SindenAgent
from sinden.kernel.state import TaskStatus
from sinden.llm.capabilities import ModelCapabilities
from sinden.llm.interface import ModelRequest, ModelResponse
from sinden.llm.registry import ModelDescriptor, ModelRegistry
from sinden.llm.router import ModelRouter


class FakeAdapter:
    def __init__(self, model_id, provider, answer):
        self.model_id = model_id
        self.provider = provider
        self.answer = answer
        self.requests = []

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        return ModelResponse(
            text=self.answer,
            model_id=self.model_id,
            provider=self.provider,
            input_tokens=12,
            output_tokens=8,
            finish_reason="stop",
        )


def register_model(registry, model_id, provider, local, answer):
    adapter = FakeAdapter(model_id, provider, answer)
    registry.register(
        ModelDescriptor(
            model_id=model_id,
            provider=provider,
            capabilities=ModelCapabilities(max_context_tokens=8192),
            local=local,
        ),
        adapter,
    )
    return adapter


def test_agent_runs_complete_request_and_records_memory():
    registry = ModelRegistry()
    adapter = register_model(
        registry, "test-native", "sinden-native", True, "SINDEN response"
    )
    agent = SindenAgent(router=ModelRouter(registry))

    result = agent.run("Explain SINDEN architecture", session_id="session-a")

    assert result.succeeded
    assert result.task.status == TaskStatus.SUCCEEDED
    assert result.response is not None
    assert result.response.text == "SINDEN response"
    assert result.token_usage == 20
    assert adapter.requests[0].metadata["session_id"] == "session-a"
    assert adapter.requests[0].metadata["plan"]["agent"] == "SINDEN"

    messages = agent.working_memory.get("session-a", "messages")
    assert [message["role"] for message in messages] == ["user", "assistant"]
    events = agent.episodic_memory.list_events("session-a")
    assert [event.kind for event in events] == [
        "request_received", "task_succeeded"
    ]


def test_agent_conversation_history_is_reused():
    registry = ModelRegistry()
    adapter = register_model(
        registry, "test-local", "local", True, "Answer"
    )
    agent = SindenAgent(router=ModelRouter(registry))

    agent.run("First question", session_id="history")
    agent.run("Second question", session_id="history")

    second_request = adapter.requests[1]
    assert [message["role"] for message in second_request.messages] == [
        "user", "assistant", "user"
    ]
    assert second_request.messages[-1]["content"] == "Second question"


def test_local_model_works_after_external_model_is_removed():
    registry = ModelRegistry()
    register_model(
        registry, "external-model", "external-provider", False, "External"
    )
    local_adapter = register_model(
        registry, "local-model", "local-provider", True, "Local response"
    )

    assert registry.unregister("external-model")
    agent = SindenAgent(router=ModelRouter(registry))
    result = agent.run("Run locally", local_only=True)

    assert result.succeeded
    assert result.response is not None
    assert result.response.model_id == "local-model"
    assert local_adapter.requests


def test_agent_reports_missing_model_without_fabricating_response():
    agent = SindenAgent(router=ModelRouter(ModelRegistry()))

    result = agent.run("Test without a registered model")

    assert result.task.status == TaskStatus.FAILED
    assert result.response is None
    assert "No enabled model" in (result.task.error or "")
    events = agent.episodic_memory.list_events(result.session_id)
    assert events[-1].kind == "task_failed"


def test_empty_session_id_is_rejected():
    agent = SindenAgent()
    import pytest

    with pytest.raises(ValueError, match="session_id"):
        agent.run("Test", session_id="")


def test_cancelled_task_does_not_generate_response():
    registry = ModelRegistry()
    adapter = register_model(
        registry, "cancel-model", "local", True, "Should not appear"
    )
    agent = SindenAgent(router=ModelRouter(registry))

    result = agent.run(
        "Cancel this task",
        session_id="cancel-session",
        cancel_check=lambda: True,
    )

    assert result.task.status == TaskStatus.CANCELLED
    assert result.response is None
    assert not adapter.requests
    assert agent.episodic_memory.list_events("cancel-session")[-1].kind == (
        "task_cancelled"
    )


def test_local_only_rejects_external_only_registry():
    registry = ModelRegistry()
    register_model(
        registry, "remote-only", "remote", False, "External answer"
    )
    agent = SindenAgent(router=ModelRouter(registry))

    result = agent.run("Must remain local", local_only=True)

    assert result.task.status == TaskStatus.FAILED
    assert result.response is None
    assert "No enabled model" in (result.task.error or "")


def test_model_with_insufficient_context_is_rejected():
    registry = ModelRegistry()
    adapter = FakeAdapter("tiny-model", "local", "Answer")
    registry.register(
        ModelDescriptor(
            model_id="tiny-model",
            provider="local",
            capabilities=ModelCapabilities(max_context_tokens=10),
            local=True,
        ),
        adapter,
    )
    agent = SindenAgent(router=ModelRouter(registry))

    result = agent.run("Context capacity test", max_tokens=100)

    assert result.task.status == TaskStatus.FAILED
    assert result.response is None
    assert "No enabled model" in (result.task.error or "")
    assert not adapter.requests


def test_token_budget_exceeded_marks_task_failed():
    from sinden.kernel.budget import BudgetLimits

    registry = ModelRegistry()
    register_model(
        registry, "budget-model", "local", True, "A response"
    )
    agent = SindenAgent(router=ModelRouter(registry))

    result = agent.run(
        "Budget test",
        budget_limits=BudgetLimits(
            max_steps=2,
            max_tokens=10,
            timeout_seconds=10,
        ),
    )

    assert result.task.status == TaskStatus.FAILED
    assert result.response is None
    assert "Token budget exceeded" in (result.task.error or "")
    assert result.token_usage == 20
