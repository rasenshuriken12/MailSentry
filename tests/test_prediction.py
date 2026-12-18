"""Prediction service and request-schema tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.ml.model_loader import ModelRegistry, ModelUnavailable
from app.ml.preprocessing import build_email_text
from app.schemas.email import AnalyzeRequest
from app.schemas.prediction import AnalyzeResponse
from app.services.prediction_service import predict


def test_valid_email_prediction(bundle):
    prediction = predict(bundle, "claim your reward now", "click here to claim your limited offer")
    assert prediction.decision.classification in {"Spam", "Legitimate", "Needs Review"}
    assert 0.0 <= prediction.decision.spam_score <= 1.0
    assert prediction.decision.probability_kind in {"calibrated_probability", "model_score"}
    assert prediction.latency_ms >= 0


def test_body_only_email(bundle):
    prediction = predict(bundle, "", "please review the attached agenda before the meeting")
    assert prediction.text == "please review the attached agenda before the meeting"
    assert prediction.decision.classification in {"Spam", "Legitimate", "Needs Review"}


def test_subject_only_email(bundle):
    prediction = predict(bundle, "quarterly report ready", "")
    assert prediction.text == "quarterly report ready"
    assert prediction.decision.classification in {"Spam", "Legitimate", "Needs Review"}


def test_both_fields_empty_is_legitimate_with_zero_score(bundle):
    prediction = predict(bundle, "", "")
    assert prediction.text == ""
    assert prediction.decision.spam_score == 0.0
    assert prediction.decision.classification == "Legitimate"


def test_subject_and_body_are_combined():
    assert build_email_text("Subject line", "Body text") == "Subject line\n\nBody text"
    assert build_email_text("  ", "Body text") == "Body text"
    assert build_email_text(None, None) == ""


def test_malformed_request_extra_field():
    with pytest.raises(ValidationError):
        AnalyzeRequest(subject="a", body="b", unexpected="x")


def test_malformed_request_null_bytes():
    with pytest.raises(ValidationError):
        AnalyzeRequest(subject="a", body="bad\x00text")


def test_oversized_body_rejected():
    from app.config import settings

    with pytest.raises(ValidationError):
        AnalyzeRequest(subject="a", body="x" * (settings.max_body_chars + 1))


def test_raw_text_is_passed_through_unchanged(bundle):
    """The notebook fed raw email text (HTML included) to the vectoriser."""
    from app.ml.preprocessing import raw_email_text

    body = '<html><body><font face="Arial">Claim your reward</font></body></html>'
    assert raw_email_text("Subject line", body) == f"Subject line\n\n{body}"
    assert bundle.transform(body) == body


def test_explanation_uses_linear_coefficients(bundle):
    explanation = bundle.explain("Subject: Verify\n\nYour account will be suspended. Click here to claim your reward.")
    assert "linear feature contributions" in explanation["method"]
    assert explanation["spam_terms"], "expected contributing tokens"
    top = explanation["spam_terms"][0]
    assert top["contribution"] > 0
    assert isinstance(top["sources"], list)


def test_model_artifact_unavailable(tmp_path):
    registry = ModelRegistry(models_dir=tmp_path / "no-models", artifact_dir=tmp_path / "no-artifacts")
    with pytest.raises(ModelUnavailable) as excinfo:
        registry.load()
    assert "Notebook artifacts missing" in str(excinfo.value)


def test_prediction_output_schema(bundle):
    """The analyse payload must validate against the declared response model."""
    from app.services.email_analyzer import analyze

    result = analyze(
        bundle,
        subject="claim your reward",
        body="click here to claim your reward now http://bit.ly/abc",
        record_history=False,
    )
    validated = AnalyzeResponse.model_validate(result)
    assert validated.prediction.classification in {"Spam", "Legitimate", "Needs Review"}
    assert validated.explanation.method
    assert isinstance(validated.url_analysis.urls, list)
    assert 0 <= validated.risk.risk_score <= 100


def test_explanation_terms_come_from_the_model(bundle):
    from app.services.email_analyzer import analyze

    result = analyze(
        bundle,
        subject="Verify your account",
        body="Your account will be suspended. Click here to claim your reward.",
        record_history=False,
    )
    terms = result["explanation"]["top_spam_terms"]
    assert terms, "expected at least one contributing term"
    vocabulary = set(bundle.vectorizer.get_feature_names_out())
    for term in terms:
        # every term the UI shows is a real vocabulary entry of the fitted vectoriser
        assert term["term"] in vocabulary
        assert term["contribution"] > 0
