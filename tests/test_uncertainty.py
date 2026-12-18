"""Uncertainty layer: three-way classification and threshold boundaries."""

from __future__ import annotations

import pytest

from app.services.uncertainty_service import (
    LEGITIMATE,
    NEEDS_REVIEW,
    SPAM,
    band_description,
    classify,
)

SPAM_T = 0.70
REVIEW_T = 0.55


def test_high_confidence_spam():
    decision = classify(0.95, SPAM_T, REVIEW_T, calibrated=True)
    assert decision.classification == SPAM
    assert decision.is_uncertain is False
    assert decision.probability_kind == "calibrated_probability"


def test_high_confidence_legitimate():
    decision = classify(0.02, SPAM_T, REVIEW_T, calibrated=True)
    assert decision.classification == LEGITIMATE
    assert decision.is_uncertain is False


def test_uncertain_prediction_is_needs_review():
    decision = classify(0.62, SPAM_T, REVIEW_T, calibrated=True)
    assert decision.classification == NEEDS_REVIEW
    assert decision.is_uncertain is True
    assert "review band" in decision.reason


def test_boundary_at_spam_threshold_is_spam():
    decision = classify(SPAM_T, SPAM_T, REVIEW_T, calibrated=True)
    assert decision.classification == SPAM


def test_boundary_just_below_spam_threshold_is_review():
    decision = classify(SPAM_T - 1e-6, SPAM_T, REVIEW_T, calibrated=True)
    assert decision.classification == NEEDS_REVIEW


def test_boundary_at_review_threshold_is_review():
    decision = classify(REVIEW_T, SPAM_T, REVIEW_T, calibrated=True)
    assert decision.classification == NEEDS_REVIEW


def test_boundary_just_below_review_threshold_is_legitimate():
    decision = classify(REVIEW_T - 1e-6, SPAM_T, REVIEW_T, calibrated=True)
    assert decision.classification == LEGITIMATE


def test_scores_are_clamped():
    assert classify(1.7, SPAM_T, REVIEW_T, calibrated=True).spam_score == 1.0
    assert classify(-0.4, SPAM_T, REVIEW_T, calibrated=True).spam_score == 0.0


def test_uncalibrated_model_reports_model_score():
    decision = classify(0.9, SPAM_T, REVIEW_T, calibrated=False)
    assert decision.probability_kind == "model_score"


def test_band_description_matches_thresholds():
    band = band_description(SPAM_T, REVIEW_T)
    assert band["review_band"] == [REVIEW_T, SPAM_T]
    assert band["legitimate_below"] == REVIEW_T
    assert band["spam_at_or_above"] == SPAM_T


def test_thresholds_come_from_the_artifact(bundle):
    """The deployed thresholds must be the tuned ones, not a hardcoded 0.5."""
    assert bundle.spam_threshold == pytest.approx(0.5)
    assert bundle.review_threshold == pytest.approx(0.4)
    decision = classify(0.4, bundle.spam_threshold, bundle.review_threshold, bundle.calibrated)
    assert decision.classification == NEEDS_REVIEW
