"""Validated configuration for explicit model selection."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from .registry import ModelRegistry
from .router import ModelRouter


@dataclass(frozen=True)
class ModelSelectionConfig:
    selection_mode: str
    provider: str
    model_id: str

    def __post_init__(self) -> None:
        if self.selection_mode != "manual":
            raise ValueError(
                "ModelSelectionConfig currently supports selection_mode='manual' only."
            )

        for field_name in ("provider", "model_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string.")

    @classmethod
    def from_file(
        cls,
        path: str | Path,
    ) -> "ModelSelectionConfig":
        raw: Any = json.loads(Path(path).read_text(encoding="utf-8"))

        if not isinstance(raw, dict):
            raise ValueError("Model selection configuration must be a JSON object.")

        allowed = {"selection_mode", "provider", "model_id"}
        unknown = set(raw) - allowed
        missing = allowed - set(raw)

        if unknown:
            raise ValueError(
                f"Unknown model selection fields: {', '.join(sorted(unknown))}"
            )
        if missing:
            raise ValueError(
                f"Missing model selection fields: {', '.join(sorted(missing))}"
            )

        return cls(
            selection_mode=raw["selection_mode"],
            provider=raw["provider"],
            model_id=raw["model_id"],
        )

    def create_router(self, registry: ModelRegistry) -> ModelRouter:
        """Create a router pinned to this explicit provider/model pair."""
        return ModelRouter(
            registry,
            selection_mode=self.selection_mode,
            selected_provider=self.provider,
            selected_model_id=self.model_id,
        )
