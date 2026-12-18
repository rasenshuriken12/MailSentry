"""Controlled mutation testing.

Two families of transformation, deliberately kept apart because they test
different properties:

* **Formatting-preserving** -- capitalisation, whitespace, line breaks,
  punctuation and benign HTML. The words themselves are untouched, so a
  well-behaved model should score them almost identically.
* **Text variation** -- character substitutions and word splitting. These change
  the characters or the token boundaries, so the vocabulary the model was
  trained on no longer matches and a score change is expected.

Each mutation is a pure function of (subject, body) -> (subject, body); the
input is never modified in place. Every label and description states exactly
what the implementation does: nothing here claims to change spacing between
characters when it only changes spacing between words.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from app.ml.model_loader import EmailModel
from app.ml.preprocessing import raw_email_text
from app.services.prediction_service import predict
from app.services.uncertainty_service import classify

Transform = Callable[[str], str]

PREVIEW_CHARS = 320

GROUP_FORMATTING = "formatting"
GROUP_TEXT_VARIATION = "text_variation"

GROUPS: dict[str, dict] = {
    GROUP_FORMATTING: {
        "key": GROUP_FORMATTING,
        "label": "Formatting-preserving tests",
        "description": (
            "Change how the email is written, not which words it contains. A model that reads "
            "tokens should score these almost identically."
        ),
        "content_changing": False,
        "expectation": "Scores should stay close to the original.",
    },
    GROUP_TEXT_VARIATION: {
        "key": GROUP_TEXT_VARIATION,
        "label": "Text variation tests",
        "description": (
            "Change the characters or the word boundaries themselves. These probe tokenisation "
            "and vocabulary coverage, so some score movement is expected."
        ),
        "content_changing": True,
        "expectation": "Scores may move; the question is how far.",
    },
}


def _apply(text: str, fn: Transform) -> str:
    return fn(text) if text else text


# --------------------------------------------------------------------------- #
# Formatting-preserving transformations
# --------------------------------------------------------------------------- #
def _uppercase(text: str) -> str:
    return text.upper()


def _lowercase(text: str) -> str:
    return text.lower()


def _extra_whitespace(text: str) -> str:
    """Two spaces wherever one space sat *between words*.

    Only a single space with non-space characters on both sides is doubled, so
    no space is ever inserted inside a word.
    """
    return re.sub(r"(?<=\S) (?=\S)", "  ", text)


def _collapse_whitespace(text: str) -> str:
    """Every run of whitespace (spaces, tabs, newlines) becomes one space."""
    return re.sub(r"\s+", " ", text).strip()


def _line_breaks(text: str) -> str:
    """The space after a sentence-ending mark becomes a newline."""
    return re.sub(r"(?<=[.!?])\s+", "\n", text)


def _double_line_spacing(text: str) -> str:
    """A blank line is inserted after every line."""
    return re.sub(r"\n", "\n\n", text)


def _strip_punctuation(text: str) -> str:
    """Runs of . , ; : ! ? are deleted; the words are untouched."""
    out = re.sub(r"[!?.,;:]{1,}", "", text)
    return re.sub(r" {2,}", " ", out)


def _add_sentence_periods(text: str) -> str:
    """A full stop is appended to each line that does not already end with punctuation."""
    lines = []
    for line in text.split("\n"):
        stripped = line.rstrip()
        if stripped and stripped[-1] not in ".!?,;:":
            stripped = stripped + "."
        lines.append(stripped)
    return "\n".join(lines)


def _space_around_punctuation(text: str) -> str:
    """One space is placed on each side of every , . ; : ! ? mark."""
    return re.sub(r"\s*([,.;:!?])\s*", r" \1 ", text)


def _trailing_whitespace(text: str) -> str:
    """Three spaces are appended to the end of every line."""
    return "\n".join(line + "   " for line in text.split("\n"))


def _html_formatting(text: str) -> str:
    """Each paragraph is wrapped in <p> tags with <br/> between them."""
    paragraphs = [p for p in text.split("\n") if p.strip()]
    if not paragraphs:
        return text
    body = "".join(f"<p>{p}</p><br/>" for p in paragraphs)
    return f'<div style="font-family:Arial,sans-serif">{body}</div>'


# --------------------------------------------------------------------------- #
# Text-variation transformations
# --------------------------------------------------------------------------- #
LOOKALIKES = str.maketrans({"a": "4", "e": "3", "i": "1", "l": "1", "o": "0", "s": "5"})

_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def _character_substitution(text: str) -> str:
    """Letters a e i l o s become 4 3 1 1 0 5 in every other word of 4+ letters.

    Deterministic (no randomness) so a run can be reproduced exactly.
    """
    index = {"n": 0}

    def repl(match: re.Match) -> str:
        word = match.group(0)
        if len(word) < 4:
            return word
        index["n"] += 1
        return word.translate(LOOKALIKES) if index["n"] % 2 == 1 else word

    return _WORD_RE.sub(repl, text)


def _word_splitting(text: str) -> str:
    """A single space is inserted at the midpoint of every word of 6+ letters."""
    def repl(match: re.Match) -> str:
        word = match.group(0)
        if len(word) < 6:
            return word
        mid = len(word) // 2
        return word[:mid] + " " + word[mid:]

    return _WORD_RE.sub(repl, text)


def _compose(*fns: Transform) -> Transform:
    def run(text: str) -> str:
        out = text
        for fn in fns:
            out = fn(out)
        return out
    return run


def _combined_transformations(text: str) -> str:
    """Character substitutions and word splitting in one pass."""
    return _compose(_character_substitution, _word_splitting)(text)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MutationSpec:
    key: str
    label: str
    group: str
    description: str
    tests: str
    transform: Transform

    @property
    def content_changing(self) -> bool:
        return bool(GROUPS[self.group]["content_changing"])

    @property
    def group_label(self) -> str:
        return GROUPS[self.group]["label"]

    def as_dict(self) -> dict:
        return {
            "key": self.key,
            "label": self.label,
            "group": self.group,
            "group_label": GROUPS[self.group]["label"],
            "description": self.description,
            "tests": self.tests,
            "content_changing": self.content_changing,
        }


MUTATIONS: dict[str, MutationSpec] = {
    # -- formatting-preserving ------------------------------------------------
    "uppercase": MutationSpec(
        "uppercase",
        "All uppercase",
        GROUP_FORMATTING,
        "Upper-cases every letter in the subject and body.",
        "Does the model depend on capitalisation?",
        _uppercase,
    ),
    "lowercase": MutationSpec(
        "lowercase",
        "All lowercase",
        GROUP_FORMATTING,
        "Lower-cases every letter in the subject and body.",
        "Does the model depend on capitalisation?",
        _lowercase,
    ),
    "extra_whitespace": MutationSpec(
        "extra_whitespace",
        "Extra spaces between words",
        GROUP_FORMATTING,
        "Doubles each single space that sits between two words. No space is added inside a word.",
        "Does extra spacing between words change the score?",
        _extra_whitespace,
    ),
    "collapse_whitespace": MutationSpec(
        "collapse_whitespace",
        "Collapse whitespace",
        GROUP_FORMATTING,
        "Replaces every run of spaces, tabs and newlines with a single space.",
        "Does the model depend on the original line structure?",
        _collapse_whitespace,
    ),
    "line_breaks": MutationSpec(
        "line_breaks",
        "Line break after each sentence",
        GROUP_FORMATTING,
        "Replaces the space that follows a sentence-ending . ! or ? with a newline.",
        "Does the model depend on where lines break?",
        _line_breaks,
    ),
    "double_line_spacing": MutationSpec(
        "double_line_spacing",
        "Blank line between lines",
        GROUP_FORMATTING,
        "Inserts a blank line after every existing line.",
        "Does vertical spacing affect the score?",
        _double_line_spacing,
    ),
    "strip_punctuation": MutationSpec(
        "strip_punctuation",
        "Remove punctuation",
        GROUP_FORMATTING,
        "Deletes runs of . , ; : ! ? ; the words themselves are untouched.",
        "How much of the score comes from punctuation such as '!!!'?",
        _strip_punctuation,
    ),
    "add_sentence_periods": MutationSpec(
        "add_sentence_periods",
        "Full stop at the end of each line",
        GROUP_FORMATTING,
        "Appends a full stop to lines that do not already end with punctuation.",
        "Does adding neutral punctuation move the score?",
        _add_sentence_periods,
    ),
    "space_around_punctuation": MutationSpec(
        "space_around_punctuation",
        "Spaces around punctuation",
        GROUP_FORMATTING,
        "Places one space on each side of every , . ; : ! ? mark.",
        "Does spacing around punctuation change the score?",
        _space_around_punctuation,
    ),
    "trailing_whitespace": MutationSpec(
        "trailing_whitespace",
        "Trailing spaces on each line",
        GROUP_FORMATTING,
        "Appends three spaces to the end of every line.",
        "Does invisible trailing whitespace affect the score?",
        _trailing_whitespace,
    ),
    "html_formatting": MutationSpec(
        "html_formatting",
        "Wrap paragraphs in HTML",
        GROUP_FORMATTING,
        "Wraps each paragraph in <p> tags with <br/> between them.",
        "Does the HTML-to-text preprocessing strip markup consistently?",
        _html_formatting,
    ),
    # -- text variation -------------------------------------------------------
    "character_substitution": MutationSpec(
        "character_substitution",
        "Character substitutions",
        GROUP_TEXT_VARIATION,
        "Replaces the letters a, e, i, l, o and s with 4, 3, 1, 1, 0 and 5 in every other word "
        "of four or more letters (deterministic, no randomness).",
        "Does the model still recognise words when letters become lookalike digits?",
        _character_substitution,
    ),
    "word_splitting": MutationSpec(
        "word_splitting",
        "Split long words",
        GROUP_TEXT_VARIATION,
        "Inserts a single space at the midpoint of every word of six or more letters "
        "('reward' becomes 'rew ard').",
        "Does the model depend on whole tokens rather than fragments?",
        _word_splitting,
    ),
    "combined_transformations": MutationSpec(
        "combined_transformations",
        "Substitutions + word splitting",
        GROUP_TEXT_VARIATION,
        "Applies character substitutions and word splitting in the same pass.",
        "How much score movement do both text changes together cause?",
        _combined_transformations,
    ),
}

DEFAULT_MUTATIONS = [
    "uppercase",
    "extra_whitespace",
    "line_breaks",
    "strip_punctuation",
    "html_formatting",
    "character_substitution",
    "word_splitting",
]


def groups() -> list[dict]:
    return [dict(group) for group in GROUPS.values()]


def catalog() -> dict:
    return {
        "groups": groups(),
        "mutations": [spec.as_dict() for spec in MUTATIONS.values()],
    }


def get_spec(key: str) -> MutationSpec:
    if key not in MUTATIONS:
        raise KeyError(key)
    return MUTATIONS[key]


def mutate(spec: MutationSpec, subject: str, body: str) -> tuple[str, str]:
    """Return mutated (subject, body). Never mutates the inputs."""
    return _apply(subject, spec.transform), _apply(body, spec.transform)


def _preview(subject: str, body: str) -> tuple[str, bool]:
    combined = raw_email_text(subject, body)
    if len(combined) <= PREVIEW_CHARS:
        return combined, False
    return combined[:PREVIEW_CHARS].rstrip() + "…", True


def _group_summary(results: list[dict], group_key: str) -> dict:
    meta = GROUPS[group_key]
    rows = [r for r in results if r["group"] == group_key]
    tested = len(rows)
    stable = sum(1 for r in rows if not r["classification_changed"])
    deltas = [r["absolute_probability_change"] for r in rows]
    return {
        "key": group_key,
        "label": meta["label"],
        "description": meta["description"],
        "expectation": meta["expectation"],
        "content_changing": meta["content_changing"],
        "tested": tested,
        "stable": stable,
        "changed": tested - stable,
        "prediction_consistency": f"{stable}/{tested}" if tested else "0/0",
        "consistency_percent": round(100.0 * stable / tested, 1) if tested else None,
        "mean_absolute_probability_change": round(sum(deltas) / tested, 4) if tested else None,
        "max_absolute_probability_change": round(max(deltas), 4) if tested else None,
    }


def run(
    bundle: EmailModel,
    subject: str,
    body: str,
    mutation_keys: list[str] | None = None,
) -> dict:
    keys = mutation_keys or DEFAULT_MUTATIONS
    specs = [get_spec(k) for k in keys]

    original_subject, original_body = subject or "", body or ""
    original = predict(bundle, original_subject, original_body)
    original_score = original.decision.spam_score

    results = []
    for spec in specs:
        mut_subject, mut_body = mutate(spec, original_subject, original_body)
        mutated = predict(bundle, mut_subject, mut_body)
        changed = mutated.decision.classification != original.decision.classification
        preview, truncated = _preview(mut_subject, mut_body)
        delta = mutated.decision.spam_score - original_score
        results.append(
            {
                "mutation": spec.as_dict(),
                "group": spec.group,
                "group_label": GROUPS[spec.group]["label"],
                "content_changing": spec.content_changing,
                "mutated_subject": mut_subject,
                "mutated_body": mut_body,
                "preview": preview,
                "preview_truncated": truncated,
                "original_classification": original.decision.classification,
                "mutated_classification": mutated.decision.classification,
                "original_score": round(original_score, 4),
                "mutated_score": round(mutated.decision.spam_score, 4),
                "score_delta": round(delta, 4),
                "absolute_probability_change": round(abs(delta), 4),
                "classification_changed": changed,
                "text_changed": raw_email_text(mut_subject, mut_body) != original.text,
            }
        )

    tested = len(results)
    stable = sum(1 for r in results if not r["classification_changed"])
    changed_count = tested - stable
    deltas = [r["absolute_probability_change"] for r in results]

    by_group = [_group_summary(results, key) for key in GROUPS]

    return {
        "original": {
            "subject": original_subject,
            "body": original_body,
            "classification": original.decision.classification,
            "score": round(original_score, 4),
            "spam_threshold": original.decision.spam_threshold,
            "review_threshold": original.decision.review_threshold,
            "probability_kind": original.decision.probability_kind,
        },
        "results": results,
        "summary": {
            "mutations_tested": tested,
            "stable_predictions": stable,
            "changed_predictions": changed_count,
            "prediction_consistency": {
                "stable": stable,
                "tested": tested,
                "ratio": f"{stable}/{tested}",
                "percent": round(100.0 * stable / tested, 1) if tested else None,
            },
            "consistency_percent": round(100.0 * stable / tested, 1) if tested else 0.0,
            "max_absolute_score_delta": round(max(deltas, default=0.0), 4),
            "mean_absolute_score_delta": round(sum(deltas) / tested, 4) if tested else 0.0,
            "by_group": by_group,
        },
        "groups": groups(),
        "interpretation": {
            "meaning": (
                "Prediction consistency counts how many mutations left the classification unchanged, "
                "out of how many were run. It is a robustness indicator for this email only: it is "
                "not a security guarantee, and a stable result on a handful of edits does not show "
                "that the model resists adversarial evasion."
            ),
            "groups_note": (
                "Formatting-preserving and text-variation results are reported separately on purpose. "
                "The first asks whether presentation changes the verdict; the second asks what happens "
                "when the words themselves change. Averaging them into one number would hide both."
            ),
            "mutation_scope": (
                "Formatting: capitalisation, whitespace, line breaks, punctuation, benign HTML. "
                "Text variation: lookalike character substitution, word splitting."
            ),
        },
    }


def classify_mutation_result(bundle: EmailModel, score: float):
    return classify(score, bundle.spam_threshold, bundle.review_threshold, bundle.calibrated)
