"""Reusable text preprocessing for MailSentry.

Design rule (from the project brief): do not remove signal. Spam detection
depends on things a "clean text" pipeline normally throws away -- URLs,
exclamation runs, currency signs, odd spacing. We therefore:

* convert HTML to text (so markup does not pollute the vocabulary),
* normalise whitespace and control characters only,
* keep punctuation, digits, URLs and repeated characters intact,
* deduplicate *before* splitting so identical emails cannot leak across
  train/test boundaries.

The same functions are used by training and by inference, so the model sees
the same text shape in both.
"""

from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd

SCRIPT_STYLE_RE = re.compile(r"<\s*(script|style)\b[^>]*>.*?<\s*/\s*\1\s*>", re.IGNORECASE | re.DOTALL)
BR_RE = re.compile(r"<\s*br\s*/?\s*>", re.IGNORECASE)
BLOCK_END_RE = re.compile(r"<\s*/\s*(p|div|tr|li|h[1-6]|table|blockquote)\s*>", re.IGNORECASE)
TAG_RE = re.compile(r"<[^>]{1,2000}>")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
INLINE_WS_RE = re.compile(r"[ \t\f\v\u00a0]+")
MANY_NEWLINES_RE = re.compile(r"\n{3,}")

LABEL_ALIASES = {
    "spam": 1,
    "1": 1,
    "true": 1,
    "junk": 1,
    "ham": 0,
    "0": 0,
    "false": 0,
    "legit": 0,
    "legitimate": 0,
    "not spam": 0,
}


def html_to_text(text: str) -> str:
    """Very small HTML-to-text conversion: drop script/style, keep block breaks."""
    if not text:
        return ""
    out = SCRIPT_STYLE_RE.sub(" ", text)
    out = BR_RE.sub("\n", out)
    out = BLOCK_END_RE.sub("\n", out)
    out = TAG_RE.sub(" ", out)
    out = html.unescape(out)
    return out


def normalize_text(text: str) -> str:
    """Whitespace/control-character normalisation only. Signal-preserving."""
    if not text:
        return ""
    out = text.replace("\r\n", "\n").replace("\r", "\n")
    out = CONTROL_RE.sub(" ", out)
    out = INLINE_WS_RE.sub(" ", out)
    out = "\n".join(line.strip() for line in out.split("\n"))
    out = MANY_NEWLINES_RE.sub("\n\n", out)
    return out.strip()


def clean_field(text: object) -> str:
    """Full cleaning for one field (subject or body). NaN/None -> ''."""
    if text is None:
        return ""
    if isinstance(text, float) and pd.isna(text):
        return ""
    return normalize_text(html_to_text(str(text)))


def build_email_text(subject: str, body: str) -> str:
    """Canonical model input: subject first, then body.

    Subject is prefixed so the vectoriser can learn subject-specific n-grams
    (many spam campaigns live entirely in the subject line).
    """
    subject = clean_field(subject)
    body = clean_field(body)
    if subject and body:
        return f"{subject}\n\n{body}"
    return subject or body


def dedup_key(text: str) -> str:
    """Hash of the alphanumeric skeleton, used to find near-identical emails."""
    skeleton = re.sub(r"[^a-z0-9]+", "", text.lower())
    return hashlib.sha1(skeleton.encode("utf-8", "ignore")).hexdigest()


def normalize_label(value: object) -> int | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    key = str(value).strip().lower()
    return LABEL_ALIASES.get(key)


@dataclass
class DatasetReport:
    rows_read: int = 0
    dropped_empty: int = 0
    dropped_unlabelled: int = 0
    dropped_duplicates: int = 0
    rows_kept: int = 0
    spam: int = 0
    ham: int = 0
    duplicates_removed_by_label: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "rows_read": self.rows_read,
            "dropped_empty": self.dropped_empty,
            "dropped_unlabelled": self.dropped_unlabelled,
            "dropped_duplicates": self.dropped_duplicates,
            "rows_kept": self.rows_kept,
            "spam": self.spam,
            "ham": self.ham,
        }


def prepare_dataset(df: pd.DataFrame, report: DatasetReport | None = None) -> tuple[pd.DataFrame, DatasetReport]:
    """Clean, label and deduplicate a raw dataframe.

    Expects columns Subject/Message/Spam/Ham (Enron-Spam layout) or
    subject/body/label. Returns columns: subject, body, text, label, dedup_key.
    """
    report = report or DatasetReport()
    report.rows_read = len(df)

    cols = {c.lower().strip(): c for c in df.columns}
    subject_col = cols.get("subject")
    body_col = cols.get("message") or cols.get("body")
    label_col = cols.get("spam/ham") or cols.get("label") or cols.get("spam")
    if label_col is None or subject_col is None:
        raise ValueError(
            "Dataset must contain subject and label columns "
            f"(found: {list(df.columns)})"
        )

    subject = df[subject_col].map(clean_field)
    body = df[body_col].map(clean_field) if body_col else pd.Series([""] * len(df))
    label = df[label_col].map(normalize_label)

    work = pd.DataFrame({"subject": subject, "body": body, "label": label})

    unlabelled = work["label"].isna()
    report.dropped_unlabelled = int(unlabelled.sum())
    work = work[~unlabelled].copy()
    work["label"] = work["label"].astype(int)

    empty = (work["subject"].str.len() == 0) & (work["body"].str.len() == 0)
    report.dropped_empty = int(empty.sum())
    work = work[~empty].copy()

    work["text"] = [build_email_text(s, b) for s, b in zip(work["subject"], work["body"])]
    work["dedup_key"] = work["text"].map(dedup_key)

    before = len(work)
    by_label: dict[str, int] = {}
    for lbl, group in work.groupby("label"):
        dropped = int(group.duplicated(subset="dedup_key").sum())
        if dropped:
            by_label[str(int(lbl))] = dropped
    work = work.drop_duplicates(subset="dedup_key", keep="first").reset_index(drop=True)
    report.dropped_duplicates = before - len(work)
    report.duplicates_removed_by_label = by_label

    report.rows_kept = len(work)
    report.spam = int((work["label"] == 1).sum())
    report.ham = int((work["label"] == 0).sum())
    return work, report


def iter_texts(rows: Iterable[tuple[str, str]]) -> list[str]:
    return [build_email_text(s, b) for s, b in rows]


def raw_email_text(subject: str, body: str) -> str:
    """The notebook's input: Subject line, blank line, then the body untouched.

    The SpamAssassin vectoriser was fitted on raw text with HTML still in it (its
    top spam terms are `font`, `br`, `td`), so this deliberately does *not* run
    html_to_text() or normalise whitespace — that would move the input
    distribution away from training.
    """
    subject = (subject or "").strip()
    body = body or ""
    if subject and body:
        return f"{subject}\n\n{body}"
    return subject or body
