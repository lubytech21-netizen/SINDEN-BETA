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


def test_rust_engine_preserves_all_messages(engine, messages):
    result = engine.prepare_context(messages)
    assert result == messages
    assert len(result) == len(messages)


def test_rust_engine_preserves_long_messages(engine):
    messages = [
        {"role": "system", "content": "System instructions."},
        {"role": "user", "content": "X" * 100000},
    ]

    result = engine.prepare_context(messages)

    assert result == messages
    assert len(result[1]["content"]) == 100000


def test_rust_engine_rejects_invalid_message(engine):
    with pytest.raises((TypeError, ValueError)):
        engine.prepare_context([{"role": "user"}, "invalid"])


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
