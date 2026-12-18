"""Shared API dependencies and errors."""

from __future__ import annotations

from app.ml.model_loader import EmailModel, ModelUnavailable, registry


class ModelUnavailableError(Exception):
    """Raised when the model artifact is missing or unreadable (HTTP 503)."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def get_model() -> EmailModel:
    """FastAPI dependency: the loaded model, or a clean 503."""
    try:
        return registry.load()
    except ModelUnavailable as exc:
        raise ModelUnavailableError(str(exc)) from exc
