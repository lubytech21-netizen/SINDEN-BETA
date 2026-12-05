from typing import Callable

from .context_engine import ContextEngine
from .context_compressor import ContextCompressor


def create_rust_engine() -> ContextEngine:
    try:
        from .rust_context_engine import RustContextEngine
    except ImportError as exc:
        raise RuntimeError(
            "Rust Context Engine is unavailable. "
            "Build and install the SINDEN Rust Core first."
        ) from exc

    return RustContextEngine()


class ContextRegistry:
    """Registers and resolves available context engines."""

    def __init__(self):
        self._factories: dict[str, Callable[[], ContextEngine]] = {}
        self.register("compressor", ContextCompressor)
        self.register("rust", create_rust_engine)

    def register(
        self,
        name: str,
        factory: Callable[[], ContextEngine],
    ) -> None:
        if not name or not callable(factory):
            raise ValueError("Invalid context engine registration.")

        self._factories[name] = factory

    def create(self, name: str = "compressor") -> ContextEngine:
        factory = self._factories.get(name)

        if factory is None:
            raise ValueError(f"Unknown context engine: {name}")

        engine = factory()

        if not isinstance(engine, ContextEngine):
            raise TypeError("Engine must implement ContextEngine.")

        return engine

    def available(self) -> list[str]:
        return sorted(self._factories.keys())
