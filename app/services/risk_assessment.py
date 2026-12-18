"""Overall risk assessment.

Combines three separate signals without hiding any of them:

    risk_score = 100 * (w * spam_score + (1 - w) * url_component / 100)

* spam_score comes from the calibrated classifier (0-1).
* url_component is the worst static URL finding (0-100), or 0 when the email
  contains no links.
* w is not hand-picked: it is chosen by grid search on the threshold split to
  maximise AUC of the combined score, then validated on the test split. The
  chosen value and both AUCs are stored in artifacts/metrics.json.

The result is deliberately *not* the same number as the classifier probability,
and the UI shows both, plus the factors behind the band.
"""

from __future__ import annotations

from app.services.uncertainty_service import Decision, NEEDS_REVIEW, SPAM

BANDS = [
    (80, "Critical"),
    (60, "High"),
    (30, "Elevated"),
    (0, "Low"),
]


def risk_band(score: float) -> str:
    for threshold, name in BANDS:
        if score >= threshold:
            return name
    return "Low"


def assess(
    decision: Decision,
    url_summary: dict,
    risk_weight: float,
    validated_auc: float | None = None,
) -> dict:
    w = max(0.0, min(1.0, float(risk_weight)))
    url_component = float(url_summary.get("component_score", 0) or 0)
    ml_component = decision.spam_score
    raw = 100.0 * (w * ml_component + (1.0 - w) * (url_component / 100.0))
    score = round(min(100.0, max(0.0, raw)), 1)
    band = risk_band(score)

    factors = [
        {
            "source": "text classifier",
            "finding": f"{decision.classification} at score {ml_component:.3f}",
            "contribution": round(100.0 * w * ml_component, 1),
            "explanation": f"Weighted {int(round(w * 100))}% of the overall score.",
        }
    ]

    if url_summary.get("url_count"):
        factors.append(
            {
                "source": "url analysis",
                "finding": (
                    f"{url_summary['url_count']} link(s); worst static risk {int(url_component)}/100 "
                    f"({url_summary.get('high_risk_count', 0)} high, {url_summary.get('medium_risk_count', 0)} medium)"
                ),
                "contribution": round(100.0 * (1 - w) * (url_component / 100.0), 1),
                "explanation": f"Weighted {int(round((1 - w) * 100))}% of the overall score.",
            }
        )
    else:
        factors.append(
            {
                "source": "url analysis",
                "finding": "No links found",
                "contribution": 0.0,
                "explanation": "The URL component is 0 because there was nothing to inspect.",
            }
        )

    factors.append(
        {
            "source": "uncertainty layer",
            "finding": decision.classification,
            "contribution": None,
            "explanation": decision.reason,
        }
    )

    caveats = [
        "The overall risk score is a convenience summary, not a verdict. Read the classifier "
        "result and the URL findings separately.",
        "URL findings are static string heuristics, not threat intelligence.",
    ]
    if decision.classification == NEEDS_REVIEW:
        caveats.append(
            "This email is in the review band: the classifier is not confident, so the overall "
            "score should not be read as a decision."
        )
    if decision.classification == SPAM and not url_summary.get("url_count"):
        caveats.append(
            "The classifier flagged this as spam but no links were found, so the URL component "
            "contributes nothing and the overall score is lower than the spam score."
        )

    return {
        "risk_score": score,
        "risk_band": band,
        "formula": "risk_score = 100 * (w * spam_score + (1 - w) * url_component / 100)",
        "weight_ml": round(w, 4),
        "weight_url": round(1 - w, 4),
        "components": {
            "spam_score": round(ml_component, 4),
            "url_component": round(url_component, 2),
        },
        "factors": factors,
        "validation": {
            "weight_source": "grid search maximising AUC on the threshold split",
            "auc_test_split": validated_auc,
            "note": "See Model Performance for the validated AUC of this combination.",
        },
        "bands": {name: threshold for threshold, name in BANDS},
        "caveats": caveats,
    }
