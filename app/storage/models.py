"""Storage row shapes (plain dataclasses; the DB layer uses sqlite3)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AnalysisRecord:
    """One stored analysis.

    Content policy: when local content storage is enabled (the default), the
    original subject and body of the analysed email are kept in this instance's
    SQLite database so a past scan can be reviewed later. They are never sent
    anywhere, and deleting the row deletes the content with it.

    The list view deliberately omits the body; only the detail view carries it.
    """

    analysis_id: str
    created_at: str
    classification: str
    spam_score: float
    needs_review: bool
    risk_band: str
    risk_score: float
    url_count: int
    subject_preview: str
    model_version: str
    latency_ms: float
    subject: str = ""
    body: str = ""

    @property
    def has_content(self) -> bool:
        return bool(self.subject or self.body)

    @property
    def content_label(self) -> str:
        if self.has_content:
            return "subject and body stored locally"
        if self.subject_preview:
            return "subject preview only"
        return "no email content stored"

    def as_dict(self, include_content: bool = False) -> dict:
        data = {
            "analysis_id": self.analysis_id,
            "created_at": self.created_at,
            "classification": self.classification,
            "spam_score": self.spam_score,
            "needs_review": bool(self.needs_review),
            "risk_band": self.risk_band,
            "risk_score": self.risk_score,
            "url_count": self.url_count,
            "subject_preview": self.subject_preview,
            "model_version": self.model_version,
            "latency_ms": self.latency_ms,
            "has_content": self.has_content,
            "content_stored": self.content_label,
        }
        if include_content:
            data["subject"] = self.subject
            data["body"] = self.body
        return data
