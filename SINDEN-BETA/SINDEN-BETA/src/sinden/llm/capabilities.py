"""Machine-readable model capability declarations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelCapabilities:
    max_context_tokens: int
    modalities: tuple[str, ...] = ("text",)
    tool_calling: bool = False
    vision: bool = False
    streaming: bool = False

    def __post_init__(self) -> None:
        if self.max_context_tokens < 1:
            raise ValueError("max_context_tokens must be positive")
        if not self.modalities:
            raise ValueError("At least one modality is required")
        if self.vision and "image" not in self.modalities:
            raise ValueError("vision requires the image modality")

    def supports(
        self,
        required: tuple[str, ...] = (),
        *,
        min_context_tokens: int = 1,
        require_tool_calling: bool = False,
        require_streaming: bool = False,
    ) -> bool:
        return (
            set(required).issubset(self.modalities)
            and self.max_context_tokens >= min_context_tokens
            and (not require_tool_calling or self.tool_calling)
            and (not require_streaming or self.streaming)
        )
