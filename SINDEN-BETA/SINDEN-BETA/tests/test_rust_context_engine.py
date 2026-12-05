import pytest

import sinden_core

from sinden_beta.agent.context_engine import ContextEngine
from sinden_beta.agent.context_factory import create_context_engine
from sinden_beta.agent.context_registry import ContextRegistry
from sinden_beta.agent.rust_context_engine import RustContextEngine


@pytest.fixture
def engine():
    return RustContextEngine()


@pytest.fixture
def messages():
    return [
        {"role": "system", "content": "You are SINDEN-BETA."},
        {"role": "user", "content": "Hello SINDEN."},
        {"role": "assistant", "content": "Hello. How can I help?"},
    ]


def test_rust_core_health():
    assert sinden_core.health_check() == (
        "SINDEN Rust Core Engine: operational"
    )


def test_rust_engine_implements_context_interface(engine):
    assert isinstance(engine, ContextEngine)


def test_rust_engine_usage_matches_core(engine, messages):
    expected = sum(
        sinden_core.estimate_message_cost(message)
        for message in messages
    )
    assert engine.get_context_usage(messages) == expected


def test_rust_engine_preserves_messages_within_budget(engine, messages):
    result = engine.prepare_context(messages, 1000, 100)
    assert result == messages


def test_rust_engine_preserves_system_and_recent_message(engine):
    messages = [
        {"role": "system", "content": "System instructions."},
        {"role": "user", "content": "Old message."},
        {"role": "user", "content": "Latest message."},
    ]

    result = engine.prepare_context(messages, 30, 5)

    assert result[0] == messages[0]
    assert result[-1] == messages[-1]


def test_rust_engine_rejects_invalid_budget(engine, messages):
    with pytest.raises(ValueError):
        engine.prepare_context(messages, 10, 10)


def test_rust_engine_reset(engine):
    assert engine.reset("test-session") is None


def test_registry_registers_rust_engine():
    registry = ContextRegistry()

    assert "rust" in registry.available()
    assert isinstance(registry.create("rust"), RustContextEngine)


def test_factory_selects_rust_engine(tmp_path):
    config = """
context:
  engine: rust
  engines:
    rust:
      enabled: true
      type: compiled
    compressor:
      enabled: true
      type: builtin
"""

    config_path = tmp_path / "context.yaml"
    config_path.write_text(config, encoding="utf-8")

    engine = create_context_engine(config_path)

    assert isinstance(engine, RustContextEngine)
