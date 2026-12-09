"""Errors raised by the SINDEN model layer."""


class ModelError(RuntimeError):
    """Base model-layer error."""


class ModelUnavailable(ModelError):
    """A registered model or its backend is unavailable."""


class NoCompatibleModel(ModelError):
    """No enabled model satisfies the requested capabilities."""



class ModelSelectionError(ModelError):
    """The requested model conflicts with the configured selection policy."""
