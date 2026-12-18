"""Explanation service.

Wraps the model's linear feature contributions and adds what the UI needs:
a display-ready list of phrases and a set of terms to highlight in the email.

Nothing is generated: every phrase returned here exists in the email text and
appears in the model's vocabulary with a non-zero contribution.
"""

from __future__ import annotations

import re

from app.ml.model_loader import EmailModel

MAX_HIGHLIGHTS = 40
MIN_DISPLAY_CONTRIBUTION = 0.05


def _term_present(term: str, text_lower: str) -> bool:
    if not term:
        return False
    return term.lower() in text_lower


def build_highlights(terms: list[dict], text: str) -> list[dict]:
    """Keep only terms that literally occur in the email, as highlight spans."""
    text_lower = text.lower()
    out: list[dict] = []
    seen: set[str] = set()
    for term in terms:
        value = term["term"]
        if value in seen or not _term_present(value, text_lower):
            continue
        seen.add(value)
        out.append(
            {
                "term": value,
                "direction": term["direction"],
                "contribution": term["contribution"],
            }
        )
        if len(out) >= MAX_HIGHLIGHTS:
            break
    return out


def explain_email(bundle: EmailModel, text: str, top_k: int = 8) -> dict:
    raw = bundle.explain(text, top_k=top_k)
    spam_terms = raw.get("spam_terms", [])
    legit_terms = raw.get("legitimate_terms", [])

    display = []
    for item in spam_terms + legit_terms:
        if abs(item["contribution"]) < MIN_DISPLAY_CONTRIBUTION:
            continue
        display.append(
            {
                "term": item["term"],
                "contribution": item["contribution"],
                "direction": item["direction"],
                "weight": "pushes toward spam" if item["direction"] == "spam" else "pushes toward legitimate",
            }
        )

    return {
        "method": raw.get("method"),
        "top_spam_terms": spam_terms,
        "top_legitimate_terms": legit_terms,
        "display_terms": display,
        "highlights": build_highlights(spam_terms + legit_terms, text),
        "coverage_of_top_terms": raw.get("coverage"),
        "intercept": raw.get("intercept"),
        "model_version": bundle.version,
        "note": raw.get("note"),
        "is_heuristic": False,
    }


def count_term_hits(terms: list[dict], text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in terms:
        pattern = re.compile(r"\b" + re.escape(item["term"]) + r"\b", re.IGNORECASE)
        hits = len(pattern.findall(text))
        if hits:
            counts[item["term"]] = hits
    return counts
