from pathlib import Path
from typing import Any

import yaml


class ContextConfigError(ValueError):
    pass


def load_context_config(
    path: str | Path = "configs/context.yaml",
) -> dict[str, Any]:
    config_path = Path(path)

    if not config_path.is_file():
        raise ContextConfigError(
            f"Context config not found: {config_path}"
        )

    try:
        raw = yaml.safe_load(
            config_path.read_text(encoding="utf-8")
        )
    except yaml.YAMLError as exc:
        raise ContextConfigError(
            "Invalid context YAML"
        ) from exc

    if not isinstance(raw, dict):
        raise ContextConfigError("Config root must be a mapping")

    context = raw.get("context")

    if not isinstance(context, dict):
        raise ContextConfigError("Missing context section")

    engine = context.get("engine", "compressor")
    engines = context.get("engines", {})

    if not isinstance(engine, str) or not engine:
        raise ContextConfigError("Invalid default engine")

    if not isinstance(engines, dict):
        raise ContextConfigError("Engines must be a mapping")

    selected = engines.get(engine)

    if not isinstance(selected, dict):
        raise ContextConfigError(
            f"Engine '{engine}' is not configured"
        )

    if selected.get("enabled") is not True:
        raise ContextConfigError(
            f"Engine '{engine}' is disabled"
        )

    fallback = context.get("fallback", {})

    if not isinstance(fallback, dict):
        raise ContextConfigError("Invalid fallback configuration")

    fallback_enabled = fallback.get("enabled", False)

    if not isinstance(fallback_enabled, bool):
        raise ContextConfigError("Invalid fallback enabled setting")

    if fallback_enabled:
        fallback_engine = fallback.get("engine")

        if not isinstance(fallback_engine, str) or not fallback_engine:
            raise ContextConfigError("Invalid fallback engine")

        fallback_settings = engines.get(fallback_engine)

        if not isinstance(fallback_settings, dict):
            raise ContextConfigError(
                f"Fallback engine '{fallback_engine}' is not configured"
            )

        if fallback_settings.get("enabled") is not True:
            raise ContextConfigError(
                f"Fallback engine '{fallback_engine}' is disabled"
            )

    return context
