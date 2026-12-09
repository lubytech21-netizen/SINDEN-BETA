import pytest

from sinden.cognition.context import ContextManager


class IdentityEngine:
    def prepare_context(self, messages):
        return messages

    def reset(self, session_id):
        self.last_reset = session_id


class ReorderingEngine:
    def prepare_context(self, messages):
        return list(reversed(messages))

    def reset(self, session_id):
        pass


def test_context_manager_preserves_messages():
    messages = [{"role": "user", "content": "hello"}]
    prepared = ContextManager(IdentityEngine()).prepare(messages)
    assert prepared == messages
    assert prepared is not messages


def test_context_manager_without_engine_is_identity():
    messages = [{"role": "user", "content": "hello"}]
    assert ContextManager().prepare(messages) == messages


def test_context_manager_rejects_reordered_messages():
    messages = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two"},
    ]
    with pytest.raises(ValueError):
        ContextManager(ReorderingEngine()).prepare(messages)


def test_context_manager_rejects_invalid_messages():
    with pytest.raises(TypeError):
        ContextManager().prepare("not a message list")


def test_context_manager_reset():
    engine = IdentityEngine()
    ContextManager(engine).reset("session-1")
    assert engine.last_reset == "session-1"
