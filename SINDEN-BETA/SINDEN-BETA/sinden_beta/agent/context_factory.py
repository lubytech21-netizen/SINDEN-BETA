from pathlib import Path

from .context_config import load_context_config
from .context_registry import ContextRegistry
from .context_engine import ContextEngine


def create_context_engine(
    config_path: str | Path = "configs/context.yaml",
    registry: ContextRegistry | None = None,
) -> ContextEngine:
    config = load_context_config(config_path)
    registry = registry or ContextRegistry()

    engine_name = config.get("engine", "compressor")

    try:
        return registry.create(engine_name)
    except Exception as primary_error:
        fallback = config.get("fallback", {})

        if not fallback.get("enabled", False):
            raise RuntimeError(
                f"Context engine '{engine_name}' failed and fallback is disabled: "
                f"{primary_error}"
            ) from primary_error

        fallback_name = fallback.get("engine")

        if not fallback_name or fallback_name == engine_name:
            raise RuntimeError(
                f"Context engine '{engine_name}' failed and no distinct fallback "
                f"is available: {primary_error}"
            ) from primary_error

        try:
            return registry.create(fallback_name)
        except Exception as fallback_error:
            raise RuntimeError(
                f"Context engine '{engine_name}' failed: {primary_error}. "
                f"Fallback engine '{fallback_name}' also failed: {fallback_error}"
            ) from fallback_error
