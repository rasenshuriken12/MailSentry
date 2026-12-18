"""Test configuration.

Before anything from `app` is imported:

1. Environment variables point the model directory, artifact directory and the
   SQLite database at temporary locations, so tests never touch the real
   notebook artifacts or the real history.
2. A small TF-IDF + Logistic Regression pair is fitted on a fixture corpus and
   written in the same shape as the notebook's pickles (`spam_model.pkl`,
   `tfidf_vectorizer.pkl`, `model_metadata.pkl`), so the API tests exercise the
   real inference path in about a second. The fixture says nothing about model
   quality.
"""

from __future__ import annotations

import json
import os
import pickle
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="mailsentry-email-tests-"))
MODELS_DIR = _TMP / "models"
ARTIFACT_DIR = _TMP / "artifacts"
DB_PATH = _TMP / "history.db"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["MAILSENTRY_MODELS_DIR"] = str(MODELS_DIR)
os.environ["MAILSENTRY_ARTIFACT_DIR"] = str(ARTIFACT_DIR)
os.environ["MAILSENTRY_DB_PATH"] = str(DB_PATH)
os.environ["MAILSENTRY_HISTORY_ENABLED"] = "true"
os.environ["MAILSENTRY_STORE_EMAIL_CONTENT"] = "true"

SPAM_TEXTS = [
    "Subject: Verify your account\n\n<html><body><font face=\"Arial\">Your account will be suspended. "
    "Click here to restore access and claim your $500 reward.</font></body></html>",
    "Subject: Congratulations\n\nYou have been selected to receive a cash prize. Reply with your bank details.",
    "Subject: Final notice\n\nUrgent: verify your billing information today or lose access permanently.",
    "Subject: You won\n\nClaim your reward now, limited offer expires in 24 hours. Click here.",
    "Subject: Cheap meds\n\nLowest price prescription drugs online, no prescription needed, order today.",
]
HAM_TEXTS = [
    "Subject: Meeting notes\n\nHi team, please find the notes from yesterday's planning meeting attached. "
    "Let me know if you have questions before Friday.",
    "Subject: Re: budget\n\nThanks for sending the revised spreadsheet. The numbers look right to me.",
    "Subject: Lunch\n\nAre we still on for lunch tomorrow at the usual place? Let me know.",
    "Subject: Project timeline\n\nI have updated the schedule in the shared drive, review when you can.",
    "Subject: Vendor quotes\n\nAttaching the vendor quotes for the quarter. Nothing urgent.",
]


def _corpus() -> tuple[list[str], list[int]]:
    texts, labels = [], []
    for i in range(20):
        texts.append(f"{SPAM_TEXTS[i % len(SPAM_TEXTS)]} ref{i}")
        labels.append(1)
        texts.append(f"{HAM_TEXTS[i % len(HAM_TEXTS)]} ref{i}")
        labels.append(0)
    return texts, labels


def build_fixture_artifacts() -> None:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    texts, labels = _corpus()
    vectorizer = TfidfVectorizer(stop_words="english", max_features=2000, ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(texts)
    model = LogisticRegression(max_iter=1000, class_weight="balanced").fit(matrix, labels)

    with (MODELS_DIR / "spam_model.pkl").open("wb") as fh:
        pickle.dump(model, fh)
    with (MODELS_DIR / "tfidf_vectorizer.pkl").open("wb") as fh:
        pickle.dump(vectorizer, fh)
    with (MODELS_DIR / "model_metadata.pkl").open("wb") as fh:
        pickle.dump({"model_name": "Logistic Regression", "threshold": 0.5,
                     "features": len(vectorizer.get_feature_names_out()),
                     "trained_on": "fixture corpus"}, fh)

    metrics = {
        "model_version": "fixture-lr-0.0.1",
        "trained_at": "2026-01-01T00:00:00+00:00",
        "dataset": {"rows_used": len(texts), "spam": sum(labels),
                    "ham": len(labels) - sum(labels)},
        "splits": {"train": {"rows": 30, "spam": 15}, "calibration": {"rows": 10, "spam": 5},
                   "threshold": {"rows": 0, "spam": 0}, "test": {"rows": 10, "spam": 5}},
        "model": {"type": "TF-IDF + LogisticRegression (fixture)",
                  "model_name": "Logistic Regression"},
        "thresholds": {"spam_threshold": 0.5, "review_threshold": 0.4,
                       "policy": {"spam_threshold": "fixture policy", "review_band_width": 0.1}},
        "test_metrics": {
            "threshold": 0.5, "accuracy": 0.95, "precision": 0.95, "recall": 0.95, "f1": 0.95,
            "roc_auc": 0.95, "brier": 0.08, "false_positive_rate": 0.05, "false_negative_rate": 0.05,
            "false_positives": 1, "false_negatives": 1,
            "confusion_matrix": {"tn": 9, "fp": 1, "fn": 1, "tp": 9},
            "support": {"total": 20, "spam": 10, "ham": 10},
        },
        "test_metrics_at_default_0_5": {"f1": 0.95, "false_positive_rate": 0.05},
        "review_summary": {"needs_review_count": 1, "needs_review_share": 0.05, "spam_share": 0.45,
                           "legitimate_share": 0.5, "needs_review_spam_rate": 1.0},
        "calibration": {"method": "Platt scaling", "slope": 1.2, "intercept": 0.1,
                        "brier_uncalibrated": 0.1, "brier_calibrated": 0.08,
                        "ece_uncalibrated": 0.07, "ece_calibrated": 0.04,
                        "reliability_curve": [{"bin_low": 0.0, "bin_high": 0.5, "count": 10,
                                               "mean_predicted": 0.2, "observed_spam_rate": 0.1}],
                        "reliability_curve_uncalibrated": []},
        "threshold_sweep_on_tuning_split": [{"threshold": 0.5, "precision": 0.95, "recall": 0.95,
                                             "f1": 0.95, "false_positive_rate": 0.05,
                                             "flagged_rate": 0.5}],
        "risk_validation": {"formula": "risk_score = 100 * (w * spam_score + (1 - w) * url_component / 100)",
                            "weight_w": 1.0, "auc_test_split": 0.95,
                            "url_component_only": {"auc_test_split": 0.55}},
    }
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    info = {
        "model_version": "fixture-lr-0.0.1",
        "trained_at": "2026-01-01T00:00:00+00:00",
        "architecture": "TF-IDF + Logistic Regression (test fixture)",
        "why_this_model": "fixture",
        "dataset": {"name": "fixture corpus", "limitations": ["fixture only"]},
        "training_process": {"steps": ["fixture fit"], "reproduce": "pytest"},
        "known_limitations": ["fixture model: for tests only"],
        "not_in_scope": ["nothing"],
    }
    (ARTIFACT_DIR / "model_info.json").write_text(json.dumps(info), encoding="utf-8")

    histogram = {"edges": [0, 100, 200, 300], "counts": [4, 8, 3]}
    profile_spam = {"label": "spam", "mean": 180.0, "median": 170.0, "p90": 240.0, "max": 300,
                    "histogram": histogram}
    profile_ham = {"label": "ham", "mean": 120.0, "median": 110.0, "p90": 180.0, "max": 250,
                   "histogram": histogram}
    eda = {
        "dataset": {"name": "fixture corpus", "rows_raw": 40, "rows_used": 40, "duplicates_removed": 0,
                    "columns_raw": ["text", "target"], "columns_used": ["text", "target"]},
        "class_balance": {"ham": 20, "spam": 20, "spam_share": 0.5, "imbalance_ratio": 1.0},
        "length_features": {
            "num_characters": {"spam": profile_spam, "ham": profile_ham},
            "num_words": {"spam": profile_spam, "ham": profile_ham},
        },
        "correlation": {"columns": ["num_chars", "num_words", "target"],
                        "matrix": [[1.0, 0.9, 0.3], [0.9, 1.0, 0.2], [0.3, 0.2, 1.0]]},
        "top_tokens": {"spam": [{"token": "click", "spam_mean": 0.08, "ham_mean": 0.01, "diff": 0.07},
                                {"token": "reward", "spam_mean": 0.06, "ham_mean": 0.0, "diff": 0.06}],
                       "ham": []},
        "preprocessing": {"steps": ["parse", "extract", "tf-idf"],
                          "example": {"input": "Subject: x", "output": "raw"},
                          "vocabulary_size": len(vectorizer.get_feature_names_out())},
    }
    (ARTIFACT_DIR / "eda.json").write_text(json.dumps(eda), encoding="utf-8")

    comparison = {
        "generated_at": "2026-01-01T00:00:00+00:00",
        "dataset": {"name": "fixture", "rows_used": 40, "spam": 20, "ham": 20,
                    "split": {"train": 32, "test": 8, "random_state": 42}},
        "ranked_by": "precision",
        "models": [
            {"algorithm": "Logistic Regression", "accuracy": 0.95, "precision": 1.0, "recall": 0.9,
             "f1": 0.95, "train_seconds": 0.02, "predict_seconds": 0.001, "deployed": True},
            {"algorithm": "Naive Bayes", "accuracy": 0.9, "precision": 0.97, "recall": 0.8,
             "f1": 0.88, "train_seconds": 0.01, "predict_seconds": 0.001, "deployed": False},
        ],
        "note": "fixture comparison",
        "environment": {"scikit_learn": "fixture"},
    }
    (ARTIFACT_DIR / "model_comparison.json").write_text(json.dumps(comparison), encoding="utf-8")


build_fixture_artifacts()


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def bundle():
    from app.ml.model_loader import registry

    return registry.load(force=True)


@pytest.fixture()
def clean_history():
    from app.services import history_service

    history_service.delete_all()
    yield
    history_service.delete_all()
