import pytest

from sinden_beta.agent.context_config import (
    ContextConfigError,
    load_context_config,
)


def write_config(tmp_path, content):
    path = tmp_path / "context.yaml"
    path.write_text(content, encoding="utf-8")
    return path


def test_load_valid_context_config(tmp_path):
    path = write_config(
        tmp_path,
        """
context:
  engine: compressor
  engines:
    compressor:
      enabled: true
      type: builtin
""",
    )

    config = load_context_config(path)

    assert config["engine"] == "compressor"


def test_reject_disabled_engine(tmp_path):
    path = write_config(
        tmp_path,
        """
context:
  engine: rust
  engines:
    rust:
      enabled: false
""",
    )

    with pytest.raises(ContextConfigError, match="disabled"):
        load_context_config(path)


def test_reject_unconfigured_engine(tmp_path):
    path = write_config(
        tmp_path,
        """
context:
  engine: missing
  engines: {}
""",
    )

    with pytest.raises(ContextConfigError, match="not configured"):
        load_context_config(path)


def test_reject_invalid_yaml(tmp_path):
    path = write_config(
        tmp_path,
        """
context:
  engine: [invalid
""",
    )

    with pytest.raises(ContextConfigError, match="YAML"):
        load_context_config(path)


def test_reject_missing_context_section(tmp_path):
    path = write_config(tmp_path, "other: value")

    with pytest.raises(ContextConfigError, match="context"):
        load_context_config(path)


def test_reject_unconfigured_fallback_engine(tmp_path):
    path = write_config(
        tmp_path,
        """
context:
  engine: compressor
  engines:
    compressor:
      enabled: true
  fallback:
    enabled: true
    engine: missing
""",
    )

    with pytest.raises(ContextConfigError, match="Fallback engine.*not configured"):
        load_context_config(path)


def test_reject_disabled_fallback_engine(tmp_path):
    path = write_config(
        tmp_path,
        """
context:
  engine: compressor
  engines:
    compressor:
      enabled: true
    rust:
      enabled: false
  fallback:
    enabled: true
    engine: rust
""",
    )

    with pytest.raises(ContextConfigError, match="Fallback engine.*disabled"):
        load_context_config(path)


def test_reject_non_boolean_fallback_enabled(tmp_path):
    path = write_config(
        tmp_path,
        """
context:
  engine: compressor
  engines:
    compressor:
      enabled: true
  fallback:
    enabled: "yes"
    engine: compressor
""",
    )

    with pytest.raises(ContextConfigError, match="fallback enabled"):
        load_context_config(path)
