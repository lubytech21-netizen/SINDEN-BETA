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

    for section in ("gateway_hygiene", "agent_compression"):
        settings = context.get(section, {})
        if not isinstance(settings, dict):
            raise ContextConfigError(
                f"Invalid {section} configuration"
            )

        threshold = settings.get("threshold")
        if threshold is not None:
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not 0 < threshold <= 1
            ):
                raise ContextConfigError(
                    f"Invalid threshold in {section}"
                )

    return context
