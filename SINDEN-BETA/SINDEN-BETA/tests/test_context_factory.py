import pytest

from sinden_beta.agent.context_factory import create_context_engine
from sinden_beta.agent.context_compressor import ContextCompressor
from sinden_beta.agent.context_registry import ContextRegistry


def test_factory_creates_configured_engine(tmp_path):
    path = tmp_path / "context.yaml"
    path.write_text(
        """
context:
  engine: compressor
  engines:
    compressor:
      enabled: true
      type: builtin
""",
        encoding="utf-8",
    )

    engine = create_context_engine(path)

    assert isinstance(engine, ContextCompressor)


def test_factory_rejects_disabled_engine(tmp_path):
    path = tmp_path / "context.yaml"
    path.write_text(
        """
context:
  engine: rust
  engines:
    rust:
      enabled: false
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="disabled"):
        create_context_engine(path)


def test_registry_rejects_unknown_engine():
    registry = ContextRegistry()

    with pytest.raises(ValueError, match="Unknown context engine"):
        registry.create("unknown")


def test_registry_rejects_invalid_engine():
    registry = ContextRegistry()
    registry.register("invalid", lambda: object())

    with pytest.raises(TypeError, match="ContextEngine"):
        registry.create("invalid")


def test_factory_falls_back_when_primary_engine_fails(tmp_path):
    path = tmp_path / "context.yaml"
    path.write_text(
        """
context:
  engine: broken
  engines:
    broken:
      enabled: true
    compressor:
      enabled: true
  fallback:
    enabled: true
    engine: compressor
""",
        encoding="utf-8",
    )

    registry = ContextRegistry()

    def fail_engine():
        raise RuntimeError("Rust initialization failed")

    registry.register("broken", fail_engine)

    engine = create_context_engine(path, registry)

    assert isinstance(engine, ContextCompressor)


def test_factory_raises_when_fallback_is_disabled(tmp_path):
    path = tmp_path / "context.yaml"
    path.write_text(
        """
context:
  engine: broken
  engines:
    broken:
      enabled: true
  fallback:
    enabled: false
""",
        encoding="utf-8",
    )

    registry = ContextRegistry()

    def fail_engine():
        raise RuntimeError("Primary failure")

    registry.register("broken", fail_engine)

    with pytest.raises(RuntimeError, match="fallback is disabled"):
        create_context_engine(path, registry)


def test_factory_reports_when_both_engines_fail(tmp_path):
    path = tmp_path / "context.yaml"
    path.write_text(
        """
context:
  engine: broken
  engines:
    broken:
      enabled: true
    backup:
      enabled: true
  fallback:
    enabled: true
    engine: backup
""",
        encoding="utf-8",
    )

    registry = ContextRegistry()

    def fail_primary():
        raise RuntimeError("Primary failure")

    def fail_backup():
        raise RuntimeError("Backup failure")

    registry.register("broken", fail_primary)
    registry.register("backup", fail_backup)

    with pytest.raises(RuntimeError, match="also failed"):
        create_context_engine(path, registry)
