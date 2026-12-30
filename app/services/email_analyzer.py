"""Email analysis orchestration.

One call wires the three independent components together and keeps their
outputs separate: the text classifier, the URL analyzer and the uncertainty
layer. The overall risk summary is added on top and never replaces them.
"""

from __future__ import annotations

from datetime import datetime, timezone

from app.config import settings
from app.ml.model_loader import EmailModel
from app.ml.preprocessing import raw_email_text
from app.services import history_service
from app.services.explanation_service import explain_email
from app.services.prediction_service import predict
from app.services.risk_assessment import assess
from app.services.url_analyzer import analyze_text

GLOBAL_LIMITATIONS = [
    "The classifier is TF-IDF + Logistic Regression: it reads tokens, not intent, and it never sees "
    "the sender, the headers or the delivery context.",
    "Feature contributions show which tokens pushed the score; they are not proof of malice.",
    "This is an analysis aid, not a spam gateway, and not a guarantee that an email is safe.",
]


def analyze(
    bundle: EmailModel,
    subject: str,
    body: str,
    include_explanation: bool = True,
    record_history: bool = True,
) -> dict:
    subject = subject or ""
    body = body or ""
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    prediction = predict(bundle, subject, body)
    url_analysis = analyze_text(subject, body, limit=settings.max_urls_per_email)
    risk = assess(
        decision=prediction.decision,
        url_summary=url_analysis["summary"],
        risk_weight=bundle.risk_weight,
        validated_auc=bundle.metrics.get("risk_validation", {}).get("auc_test_split"),
    )

    explanation = (
        explain_email(bundle, prediction.text)
        if include_explanation
        else {"available": False, "reason": "Explanation not requested."}
    )

    try:
        analysis_id = history_service.record(
            classification=prediction.decision.classification,
            spam_score=prediction.decision.spam_score,
            needs_review=prediction.decision.is_uncertain,
            risk_band=risk["risk_band"],
            risk_score=risk["risk_score"],
            url_count=url_analysis["summary"]["url_count"],
            subject=subject,
            model_version=bundle.version,
            latency_ms=prediction.latency_ms,
            body=body,
        )
    except Exception:
        analysis_id = None

    return {
        "analysis_id": analysis_id,
        "created_at": created_at,
        "model": {
            "version": bundle.version,
            "trained_at": bundle.trained_at,
            "calibrated": bundle.calibrated,
            "type": "TF-IDF + Logistic Regression",
        },
        "prediction": prediction.as_dict(),
        "explanation": explanation,
        "url_analysis": url_analysis,
        "risk": risk,
        "text_preview": _preview_text(subject, body),
        "limitations": GLOBAL_LIMITATIONS,
        "disclaimer": (
            "Automated analysis only. A Spam verdict can be wrong and a Legitimate verdict does not "
            "mean the email is safe."
        ),
    }


def _preview_text(subject: str, body: str, limit: int = 6000) -> str:
    """Echo back the text used for scoring so the UI can highlight terms."""
    text = raw_email_text(subject, body)
    if len(text) <= limit:
        return text
    return text[:limit] + "\n…(truncated for display)"


def analyze_urls(subject: str, body: str) -> dict:
    result = analyze_text(subject, body, limit=settings.max_urls_per_email)
    return {
        "url_analysis": result,
        "limitations": [
            "Static inspection only: no URL was opened, resolved or looked up in any reputation service.",
            "Structural findings are heuristics; an unusual link is not automatically malicious.",
        ],
    }
