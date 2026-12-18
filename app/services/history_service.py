"""Scan history.

One row per analysis. The row holds the verdict, scores, risk band, URL count,
the model version, the timestamp and -- when local content storage is enabled --
the original subject and body of the email, so a past scan can be reviewed.

Content rules:
  * the stored email is always the *original* input, never a Mutation Lab copy;
  * nothing is transmitted anywhere;
  * deleting a row deletes its stored subject and body with it;
  * the list endpoint never returns the body, only the detail endpoint does.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from app.config import settings
from app.storage.database import Database
from app.storage.models import AnalysisRecord

CLASSIFICATIONS = ("Spam", "Legitimate", "Needs Review")

CONTENT_POLICY = (
    "Scan history stores the text of every analysed message locally in this instance's SQLite "
    "database so you can review a past scan. Nothing is sent to external services and links are "
    "never opened. Deleting a scan removes its stored text."
)


def _db() -> Database:
    return Database(settings.database_path)


def _preview(subject: str) -> str:
    if not settings.store_subject_preview or not subject:
        return ""
    cleaned = " ".join(subject.split())
    if len(cleaned) <= settings.subject_preview_chars:
        return cleaned
    return cleaned[: settings.subject_preview_chars - 1].rstrip() + "…"


def _stored_content(subject: str, body: str) -> tuple[str, str]:
    """Full subject/body when enabled, otherwise empty strings."""
    if not settings.store_email_content:
        return "", ""
    subject = (subject or "")[: settings.max_subject_chars]
    body = (body or "")[: settings.max_body_chars]
    return subject, body


def record(
    classification: str,
    spam_score: float,
    needs_review: bool,
    risk_band: str,
    risk_score: float,
    url_count: int,
    subject: str,
    model_version: str,
    latency_ms: float,
    body: str = "",
) -> str:
    analysis_id = uuid.uuid4().hex
    if not settings.history_enabled:
        return analysis_id
    stored_subject, stored_body = _stored_content(subject, body)
    db = _db()
    db.execute(
        """INSERT INTO analyses
           (analysis_id, created_at, classification, spam_score, needs_review,
            risk_band, risk_score, url_count, subject_preview, model_version, latency_ms,
            subject, body)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            analysis_id,
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            classification,
            round(float(spam_score), 4),
            1 if needs_review else 0,
            risk_band,
            round(float(risk_score), 1),
            int(url_count),
            _preview(subject or body),
            model_version,
            round(float(latency_ms), 2),
            stored_subject,
            stored_body,
        ),
    )
    _trim(db)
    return analysis_id


def _trim(db: Database) -> None:
    rows = db.query("SELECT COUNT(*) AS n FROM analyses")
    total = rows[0]["n"] if rows else 0
    if total > settings.history_max_rows:
        db.execute(
            """DELETE FROM analyses WHERE analysis_id IN (
                   SELECT analysis_id FROM analyses ORDER BY created_at ASC LIMIT ?
               )""",
            (total - settings.history_max_rows,),
        )


def _to_record(row) -> AnalysisRecord:
    keys = set(row.keys())
    return AnalysisRecord(
        analysis_id=row["analysis_id"],
        created_at=row["created_at"],
        classification=row["classification"],
        spam_score=row["spam_score"],
        needs_review=bool(row["needs_review"]),
        risk_band=row["risk_band"],
        risk_score=row["risk_score"],
        url_count=row["url_count"],
        subject_preview=row["subject_preview"],
        model_version=row["model_version"],
        latency_ms=row["latency_ms"],
        subject=(row["subject"] or "") if "subject" in keys else "",
        body=(row["body"] or "") if "body" in keys else "",
    )


def list_analyses(
    limit: int = 50,
    offset: int = 0,
    classification: str | None = None,
    query: str | None = None,
) -> dict:
    if not settings.history_enabled:
        return {"enabled": False, "total": 0, "items": []}
    db = _db()
    clauses, params = [], []
    if classification and classification in CLASSIFICATIONS:
        clauses.append("classification = ?")
        params.append(classification)
    if query:
        like = f"%{query.strip()}%"
        clauses.append("(subject_preview LIKE ? OR subject LIKE ? OR body LIKE ?)")
        params.extend([like, like, like])
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    params = tuple(params)
    total = db.query(f"SELECT COUNT(*) AS n FROM analyses{where}", params)[0]["n"]
    # The body is deliberately not selected here: the list stays small.
    rows = db.query(
        f"""SELECT analysis_id, created_at, classification, spam_score, needs_review,
                   risk_band, risk_score, url_count, subject_preview, model_version, latency_ms,
                   (CASE WHEN subject IS NOT NULL AND subject != '' THEN 1 ELSE 0 END) AS has_subject
            FROM analyses{where}
            ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?""",
        params + (int(limit), int(offset)),
    )
    items = []
    for row in rows:
        record = _to_record(row)
        item = record.as_dict()
        item["has_content"] = bool(row["has_subject"])
        item["content_stored"] = (
            "subject and body stored locally" if item["has_content"]
            else ("subject preview only" if record.subject_preview else "no email content stored")
        )
        items.append(item)
    return {
        "enabled": True,
        "total": int(total),
        "limit": int(limit),
        "offset": int(offset),
        "items": items,
        "content_policy": CONTENT_POLICY,
    }


def get(analysis_id: str) -> AnalysisRecord | None:
    """Full record, including the stored subject and body."""
    if not settings.history_enabled:
        return None
    rows = _db().query("SELECT * FROM analyses WHERE analysis_id = ?", (analysis_id,))
    return _to_record(rows[0]) if rows else None


def delete(analysis_id: str) -> bool:
    """Remove the row: verdict, scores, subject and body all go with it."""
    if not settings.history_enabled:
        return False
    cur = _db().execute("DELETE FROM analyses WHERE analysis_id = ?", (analysis_id,))
    return cur.rowcount > 0


def delete_all() -> int:
    if not settings.history_enabled:
        return 0
    cur = _db().execute("DELETE FROM analyses")
    return cur.rowcount


def stats() -> dict:
    if not settings.history_enabled:
        return {
            "enabled": False,
            "total": 0,
            "by_classification": {c: 0 for c in CLASSIFICATIONS},
            "average_score": None,
            "recent": [],
            "content_policy": CONTENT_POLICY,
        }
    db = _db()
    rows = db.query("SELECT classification, COUNT(*) AS n FROM analyses GROUP BY classification")
    by_class = {c: 0 for c in CLASSIFICATIONS}
    for r in rows:
        by_class[r["classification"]] = int(r["n"])
    total = sum(by_class.values())
    avg = db.query("SELECT AVG(spam_score) AS a FROM analyses")[0]["a"]
    recent = db.query(
        """SELECT analysis_id, created_at, classification, spam_score, needs_review,
                  risk_band, risk_score, url_count, subject_preview, model_version, latency_ms
           FROM analyses ORDER BY created_at DESC, rowid DESC LIMIT 5"""
    )
    return {
        "enabled": True,
        "total": total,
        "by_classification": by_class,
        "average_score": round(float(avg), 4) if avg is not None else None,
        "recent": [_to_record(r).as_dict() for r in recent],
        "content_policy": CONTENT_POLICY,
    }
