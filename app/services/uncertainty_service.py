"""Decision layer: Spam / Legitimate / Needs Review.

The thresholds come from the trained artifact, where they were chosen on a
dedicated tuning split (see app/ml/train.py::pick_thresholds). Nothing here
invents a 0.5 cut-off.

Boundary rule, applied consistently and covered by tests:
    score >= spam_threshold              -> Spam
    review_threshold <= score < spam      -> Needs Review
    score < review_threshold             -> Legitimate
"""

from __future__ import annotations

from dataclasses import dataclass

SPAM = "Spam"
LEGITIMATE = "Legitimate"
NEEDS_REVIEW = "Needs Review"


@dataclass
class Decision:
    classification: str
    spam_score: float
    spam_threshold: float
    review_threshold: float
    is_uncertain: bool
    probability_kind: str
    reason: str

    def as_dict(self) -> dict:
        return {
            "classification": self.classification,
            "spam_score": round(self.spam_score, 4),
            "spam_threshold": self.spam_threshold,
            "review_threshold": self.review_threshold,
            "is_uncertain": self.is_uncertain,
            "probability_kind": self.probability_kind,
            "reason": self.reason,
        }


def classify(
    spam_score: float,
    spam_threshold: float,
    review_threshold: float,
    calibrated: bool,
) -> Decision:
    score = float(max(0.0, min(1.0, spam_score)))
    kind = "calibrated_probability" if calibrated else "model_score"

    if score >= spam_threshold:
        label = SPAM
        reason = (
            f"Score {score:.3f} is at or above the spam threshold {spam_threshold:.2f}, "
            "which was tuned to keep false positives on legitimate messages low."
        )
    elif score >= review_threshold:
        label = NEEDS_REVIEW
        reason = (
            f"Score {score:.3f} sits in the review band "
            f"[{review_threshold:.2f}, {spam_threshold:.2f}). The model is not confident enough "
            "to auto-classify, so a human should look at it."
        )
    else:
        label = LEGITIMATE
        reason = f"Score {score:.3f} is below the review threshold {review_threshold:.2f}."

    return Decision(
        classification=label,
        spam_score=score,
        spam_threshold=round(spam_threshold, 4),
        review_threshold=round(review_threshold, 4),
        is_uncertain=label == NEEDS_REVIEW,
        probability_kind=kind,
        reason=reason,
    )


def band_description(spam_threshold: float, review_threshold: float) -> dict:
    return {
        "legitimate_below": round(review_threshold, 4),
        "review_band": [round(review_threshold, 4), round(spam_threshold, 4)],
        "spam_at_or_above": round(spam_threshold, 4),
    }
