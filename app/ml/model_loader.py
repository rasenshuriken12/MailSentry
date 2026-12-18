"""Loading the notebook's artifacts.

The model is the one from `notebooks/spamassassin_email_spam.ipynb`: a TF-IDF
vectoriser (10,000 features, 1–2 grams) feeding the best classifier by precision,
saved as `models/{spam_model, tfidf_vectorizer, model_metadata}.pkl`.

The registry loads it once, lazily, on first use. Nothing is trained at startup.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

from app.config import settings
from app.ml.email_model import EmailModel, ModelUnavailable, load_artifacts

logger = logging.getLogger(__name__)

__all__ = ["EmailModel", "ModelRegistry", "ModelUnavailable", "registry"]


class ModelRegistry:
    """Thread-safe lazy loader for the notebook artifacts."""

    def __init__(self, models_dir: Path | None = None, artifact_dir: Path | None = None) -> None:
        self._models_dir = Path(models_dir) if models_dir else settings.models_dir
        self._artifact_dir = Path(artifact_dir) if artifact_dir else settings.artifact_dir
        self._bundle: EmailModel | None = None
        self._error: str | None = None
        self._lock = threading.Lock()

    @property
    def artifact_dir(self) -> Path:
        return self._artifact_dir

    def load(self, force: bool = False) -> EmailModel:
        with self._lock:
            if self._bundle is not None and not force:
                return self._bundle
            try:
                bundle = load_artifacts(self._models_dir, self._artifact_dir)
            except ModelUnavailable as exc:
                self._error = str(exc)
                raise
            except Exception as exc:  # pragma: no cover - corrupt artifact
                self._error = f"Model artifacts could not be loaded ({exc.__class__.__name__})."
                logger.exception("Failed to load notebook artifacts")
                raise ModelUnavailable(self._error) from exc

            self._bundle = bundle
            self._error = None
            logger.info("Loaded model %s (%s)", bundle.version, bundle.model_name)
            return bundle

    def try_load(self) -> EmailModel | None:
        try:
            return self.load()
        except ModelUnavailable:
            return None

    def unavailable_reason(self) -> str:
        if self._bundle is not None:
            return ""
        return self._error or "Model has not been loaded."

    def status(self) -> dict:
        bundle = self.try_load()
        if bundle is None:
            return {"loaded": False, "reason": self.unavailable_reason(), "version": None}
        return bundle.status()


def read_artifact(name: str) -> dict:
    """Read a JSON artifact next to the model, or {} when it is missing."""
    path = settings.artifact_dir / name
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        logger.warning("Artifact %s could not be parsed", name)
        return {}


registry = ModelRegistry()
