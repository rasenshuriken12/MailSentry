"""The notebook's fitted artifacts, wrapped for the API.

Artifacts come straight from the notebook run:

    models/tfidf_vectorizer.pkl   TfidfVectorizer(stop_words='english', max_df=0.95,
                                                 min_df=2, ngram_range=(1,2), max_features=10000)
    models/spam_model.pkl         the best model by precision (Logistic Regression)
    models/model_metadata.pkl     {'model_name', 'threshold', 'features', 'trained_on'}

Nothing is retrained here. The wrapper only loads them, feeds text through the
same vectoriser, and exposes what the interface needs: a spam probability, the
decision score, and an honest explanation.

Important: the notebook trained on **raw** email text — subject plus the decoded
body, HTML included. Its top spam terms are `font`, `br`, `td`, `href`, so the
vectoriser learned markup. Feeding it HTML-stripped text would move the input
distribution away from training, so this module passes text through unchanged.

Explanation method
------------------
For a linear model the decision is `sum(tfidf_i * coef_i) + intercept`, so each
token's contribution is exact and the numbers add up to the score. Naive Bayes
falls back to its log-probability difference. Anything else returns no
explanation rather than an invented one.
"""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class ModelUnavailable(RuntimeError):
    """Raised when the notebook artifacts cannot be loaded."""


@dataclass
class ExplanationTerm:
    term: str
    contribution: float
    direction: str
    tfidf: float

    def as_dict(self) -> dict:
        return {
            "term": self.term,
            "contribution": round(self.contribution, 5),
            "direction": self.direction,
            "tfidf": round(self.tfidf, 5),
            "sources": [],
        }


class EmailModel:
    """Their fitted vectoriser + classifier, plus the API-facing helpers."""

    def __init__(
        self,
        model: Any,
        vectorizer: Any,
        *,
        metadata: dict | None = None,
        version: str = "tfidf-lr-spamassassin-1.0.0",
        trained_at: str = "unknown",
        calibration: dict | None = None,
        spam_threshold: float = 0.5,
        review_threshold: float = 0.4,
        metrics: dict | None = None,
        info: dict | None = None,
    ) -> None:
        self.model = model
        self.vectorizer = vectorizer
        self.metadata = metadata or {}
        self.version = version
        self.trained_at = trained_at
        self.calibration = calibration or {}
        self.spam_threshold = spam_threshold
        self.review_threshold = review_threshold
        self.metrics = metrics or {}
        self.info = info or {}
        self.risk_weight = float((self.metrics.get("risk_validation") or {}).get("weight_w", 1.0))

        self.model_name = self.metadata.get("model_name", type(model).__name__)
        self._coef = None
        self._log_odds = None
        try:
            if hasattr(model, "coef_"):
                self._coef = np.asarray(model.coef_)[0]
        except Exception:  # pragma: no cover
            logger.warning("Could not read model.coef_; explanations disabled.")
        try:
            if self._coef is None and hasattr(model, "feature_log_prob_"):
                self._log_odds = np.asarray(model.feature_log_prob_[1]) - np.asarray(model.feature_log_prob_[0])
        except Exception:  # pragma: no cover
            pass

    # -- inference ---------------------------------------------------------
    @property
    def calibrated(self) -> bool:
        return self.calibration.get("slope") is not None

    def transform(self, text: str) -> str:
        """The notebook feeds raw text to the vectoriser; so do we."""
        return text or ""

    def raw_probabilities(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0)
        matrix = self.vectorizer.transform([self.transform(t) for t in texts])
        if hasattr(self.model, "predict_proba"):
            proba = np.asarray(self.model.predict_proba(matrix))
            classes = list(getattr(self.model, "classes_", [0, 1]))
            return proba[:, classes.index(1)] if 1 in classes else proba[:, -1]
        score = np.asarray(self.model.decision_function(matrix), dtype=float)
        return 1.0 / (1.0 + np.exp(-score))

    def decision_scores(self, texts: list[str]) -> np.ndarray:
        matrix = self.vectorizer.transform([self.transform(t) for t in texts])
        if hasattr(self.model, "decision_function"):
            return np.asarray(self.model.decision_function(matrix), dtype=float)
        proba = self.raw_probabilities(texts)
        return np.log(np.clip(proba, 1e-6, 1 - 1e-6) / np.clip(1 - proba, 1e-6, 1))

    def calibrate(self, raw: np.ndarray) -> np.ndarray:
        """Platt scaling when the artifacts carry it; otherwise pass through."""
        a = self.calibration.get("slope")
        b = self.calibration.get("intercept")
        if a is None or b is None:
            return np.asarray(raw, dtype=float)
        clipped = np.clip(np.asarray(raw, dtype=float), 1e-6, 1 - 1e-6)
        logit = np.log(clipped / (1 - clipped))
        return 1.0 / (1.0 + np.exp(-(a * logit + b)))

    def score_batch(self, texts: list[str]) -> np.ndarray:
        return self.calibrate(self.raw_probabilities(texts))

    def score(self, text: str) -> float:
        return float(self.score_batch([text])[0])

    # -- explanation -------------------------------------------------------
    def explain(self, text: str, top_k: int = 8) -> dict:
        weights = self._coef if self._coef is not None else self._log_odds
        if weights is None:
            return {
                "method": "unavailable",
                "terms": [],
                "spam_terms": [],
                "legitimate_terms": [],
                "coverage": 0.0,
                "note": "This model does not expose per-feature weights, so no explanation is shown.",
            }

        matrix = self.vectorizer.transform([self.transform(text)]).tocoo()
        names = self.vectorizer.get_feature_names_out()
        contributions = matrix.data * weights[matrix.col]
        total_abs = float(np.abs(contributions).sum()) or 1.0

        order = np.argsort(contributions)
        terms = [
            ExplanationTerm(
                term=str(names[matrix.col[i]]),
                contribution=float(contributions[i]),
                direction="spam" if contributions[i] > 0 else "legitimate",
                tfidf=float(matrix.data[i]),
            )
            for i in order
        ]

        spam_terms = [t for t in reversed(terms) if t.contribution > 0][:top_k]
        legit_terms = [t for t in terms if t.contribution < 0][:top_k]
        coverage = sum(abs(t.contribution) for t in spam_terms + legit_terms) / total_abs

        intercept = 0.0
        try:
            intercept = float(np.asarray(self.model.intercept_)[0])
        except Exception:
            pass

        method = ("linear feature contributions (TF-IDF value x coefficient)"
                  if self._coef is not None
                  else "Naive Bayes log-probability contributions")

        return {
            "method": method,
            "terms": [t.as_dict() for t in terms],
            "spam_terms": [t.as_dict() for t in spam_terms],
            "legitimate_terms": [t.as_dict() for t in legit_terms],
            "coverage": round(min(1.0, coverage), 4),
            "intercept": round(intercept, 5),
            "note": (
                "Each number is the token's TF-IDF value multiplied by its learned weight. They add "
                "up to the model's decision score for this email. They show which tokens pushed the "
                "verdict, not why the sender wrote them."
            ),
        }

    # -- metadata ----------------------------------------------------------
    def status(self) -> dict:
        return {
            "loaded": True,
            "version": self.version,
            "trained_at": self.trained_at,
            "calibrated": self.calibrated,
            "spam_threshold": self.spam_threshold,
            "review_threshold": self.review_threshold,
            "dataset_rows": (self.metrics.get("dataset") or {}).get("rows_used"),
            "test_f1": (self.metrics.get("test_metrics") or {}).get("f1"),
            "model_name": self.model_name,
        }


def load_artifacts(models_dir: Path, artifact_dir: Path) -> EmailModel:
    paths = {
        "model": models_dir / "spam_model.pkl",
        "vectorizer": models_dir / "tfidf_vectorizer.pkl",
        "metadata": models_dir / "model_metadata.pkl",
    }
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise ModelUnavailable(
            f"Notebook artifacts missing in {models_dir}: "
            + ", ".join(p.name for p in paths.values() if not p.exists())
            + ". Expected spam_model.pkl, tfidf_vectorizer.pkl and model_metadata.pkl."
        )
    try:
        model = read_artifact_file(paths["model"])
        vectorizer = read_artifact_file(paths["vectorizer"])
        try:
            metadata = read_artifact_file(paths["metadata"])
        except Exception:
            metadata = {}
    except ModelUnavailable:
        raise
    except Exception as exc:  # pragma: no cover - corrupt artifact
        raise ModelUnavailable(f"Artifacts could not be loaded ({exc.__class__.__name__}).") from exc


    def read_json(name: str) -> dict:
        path = artifact_dir / name
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    metrics = read_json("metrics.json")
    info = read_json("model_info.json")
    thresholds = metrics.get("thresholds") or {}
    metadata_threshold = metadata.get("threshold") if isinstance(metadata, dict) else None
    spam_threshold = float(thresholds.get("spam_threshold", metadata_threshold or 0.5))

    return EmailModel(
        model,
        vectorizer,
        metadata=metadata if isinstance(metadata, dict) else {},
        version=metrics.get("model_version", "tfidf-lr-spamassassin-1.0.0"),
        trained_at=metrics.get("trained_at", "unknown"),
        calibration=metrics.get("calibration") or {},
        spam_threshold=spam_threshold,
        review_threshold=float(thresholds.get("review_threshold", max(0.0, spam_threshold - 0.1))),
        metrics=metrics,
        info=info,
    )
    
def read_artifact_file(path: Path):
    """joblib first (the notebook saves that way), pickle as fallback."""
    import warnings
    try:
        import joblib
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            obj = joblib.load(path)
        for warning in caught:
            if "version" in str(warning.message).lower():
                logger.warning("Artifact %s was saved by a different library version.", path.name)
        return obj
    except Exception as joblib_error:
        try:
            with path.open("rb") as fh:
                return pickle.load(fh)
        except Exception as pickle_error:
            raise ModelUnavailable(
                f"{path.name} could not be read as joblib or pickle "
                f"({joblib_error.__class__.__name__} / {pickle_error.__class__.__name__})."
            ) from pickle_error

