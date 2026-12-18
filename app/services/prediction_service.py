"""Prediction service: text -> model score -> decision. No route logic here."""

from __future__ import annotations

import time
from dataclasses import dataclass

from app.ml.model_loader import EmailModel
from app.ml.preprocessing import raw_email_text
from app.services.uncertainty_service import Decision, classify


@dataclass
class Prediction:
    text: str
    decision: Decision
    latency_ms: float

    def as_dict(self) -> dict:
        return {
            "text_length": len(self.text),
            "latency_ms": self.latency_ms,
            **self.decision.as_dict(),
        }


def predict(bundle: EmailModel, subject: str, body: str) -> Prediction:
    text = raw_email_text(subject, body)
    started = time.perf_counter()
    score = bundle.score(text) if text.strip() else 0.0
    latency = round((time.perf_counter() - started) * 1000, 2)
    decision = classify(
        spam_score=score,
        spam_threshold=bundle.spam_threshold,
        review_threshold=bundle.review_threshold,
        calibrated=bundle.calibrated,
    )
    return Prediction(text=text, decision=decision, latency_ms=latency)


def predict_texts(bundle: EmailModel, texts: list[str]) -> list[Decision]:
    scores = bundle.score_batch(texts)
    return [
        classify(s, bundle.spam_threshold, bundle.review_threshold, bundle.calibrated)
        for s in scores
    ]
