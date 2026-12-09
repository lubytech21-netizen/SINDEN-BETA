"""SINDEN model abstraction and routing layer."""

from .interface import (
    ModelAdapter,
    ModelRequest,
    ModelResponse,
    ToolCall,
    ToolDefinition,
)
from .capabilities import ModelCapabilities
from .registry import ModelRegistry, ModelDescriptor
from .router import ModelRouter, ModelRoute
from .errors import ModelUnavailable, NoCompatibleModel, ModelSelectionError
from .config import ModelSelectionConfig

__all__ = [
    "ModelAdapter",
    "ModelRequest",
    "ModelResponse",
    "ToolCall",
    "ToolDefinition",
    "ModelCapabilities",
    "ModelRegistry",
    "ModelDescriptor",
    "ModelRouter",
    "ModelRoute",
    "ModelUnavailable",
    "NoCompatibleModel",
    "ModelSelectionError",
    "ModelSelectionConfig",
]
