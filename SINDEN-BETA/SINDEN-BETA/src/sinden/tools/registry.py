from copy import copy
from threading import RLock

from sinden.security.policy import SecurityPolicy

from .interface import ToolSpec


class ToolRegistry:
    """Thread-safe registry for explicitly allowlisted tools."""

    def __init__(self, policy: SecurityPolicy):
        self.policy = policy
        self._tools: dict[str, ToolSpec] = {}
        self._lock = RLock()
        self._sealed = False

    @property
    def is_sealed(self) -> bool:
        with self._lock:
            return self._sealed

    def seal(self) -> None:
        """Permanently prevent registry mutations."""
        with self._lock:
            self._sealed = True

    def register(self, spec: ToolSpec) -> None:
        if not isinstance(spec, ToolSpec):
            raise TypeError("Only ToolSpec instances can be registered.")

        with self._lock:
            if self._sealed:
                raise RuntimeError("Tool registry is sealed.")

            self.policy.validate_tool(
                spec.name,
                requires_shell=spec.requires_shell,
                requires_network=spec.requires_network,
            )

            if spec.name in self._tools:
                raise ValueError(f"Tool already registered: {spec.name}")

            self._tools[spec.name] = copy(spec)

    def register_many(self, specs) -> None:
        """Atomically register multiple tools or register none."""
        prepared = tuple(specs)

        if not prepared:
            raise ValueError("At least one tool specification is required.")

        names = set()
        snapshots = []

        for spec in prepared:
            if not isinstance(spec, ToolSpec):
                raise TypeError("Only ToolSpec instances can be registered.")

            if spec.name in names:
                raise ValueError(f"Duplicate tool in batch: {spec.name}")

            names.add(spec.name)
            snapshots.append(copy(spec))

        with self._lock:
            if self._sealed:
                raise RuntimeError("Tool registry is sealed.")

            for spec in snapshots:
                self.policy.validate_tool(
                    spec.name,
                    requires_shell=spec.requires_shell,
                    requires_network=spec.requires_network,
                )

            duplicates = names.intersection(self._tools)
            if duplicates:
                duplicate = sorted(duplicates)[0]
                raise ValueError(f"Tool already registered: {duplicate}")

            self._tools.update(
                (spec.name, spec) for spec in snapshots
            )

    def get(self, name: str) -> ToolSpec:
        with self._lock:
            spec = self._tools.get(name)
            if spec is None:
                raise KeyError(f"Tool not registered: {name}")
            return copy(spec)

    def list_tools(self) -> tuple[ToolSpec, ...]:
        with self._lock:
            return tuple(copy(spec) for spec in self._tools.values())

    def unregister(self, name: str) -> bool:
        with self._lock:
            if self._sealed:
                raise RuntimeError("Tool registry is sealed.")

            return self._tools.pop(name, None) is not None

    def __len__(self) -> int:
        with self._lock:
            return len(self._tools)
