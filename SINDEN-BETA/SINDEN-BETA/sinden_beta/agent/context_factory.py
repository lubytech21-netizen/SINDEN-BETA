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
    engine = registry.create(engine_name)

    return engine
