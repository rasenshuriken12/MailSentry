"""SQLite storage.

Chosen over an ORM on purpose: the schema is one table, the project has no
other database needs, and sqlite3 is in the standard library (no extra
dependency to pin). The connection is opened lazily and guarded by a lock
because FastAPI may serve requests from a thread pool.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    analysis_id     TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    classification  TEXT NOT NULL,
    spam_score      REAL NOT NULL,
    needs_review    INTEGER NOT NULL DEFAULT 0,
    risk_band       TEXT NOT NULL,
    risk_score      REAL NOT NULL,
    url_count       INTEGER NOT NULL DEFAULT 0,
    subject_preview TEXT NOT NULL DEFAULT '',
    model_version   TEXT NOT NULL,
    latency_ms      REAL NOT NULL DEFAULT 0,
    subject         TEXT,
    body            TEXT
);
CREATE INDEX IF NOT EXISTS idx_analyses_created_at ON analyses (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_analyses_classification ON analyses (classification);
"""

# Columns added after the first release. Databases created before they existed are
# migrated in place so that existing scan ids, verdicts and scores are preserved.
MIGRATION_COLUMNS = {
    "subject": "ALTER TABLE analyses ADD COLUMN subject TEXT",
    "body": "ALTER TABLE analyses ADD COLUMN body TEXT",
}


class Database:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None

    def connect(self) -> sqlite3.Connection:
        with self._lock:
            if self._conn is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._conn = sqlite3.connect(self.path, check_same_thread=False)
                self._conn.row_factory = sqlite3.Row
                self._conn.executescript(SCHEMA)
                self._migrate(self._conn)
                self._conn.commit()
            return self._conn

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        """Add any column that is missing, leaving existing rows untouched."""
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(analyses)")}
        for column, statement in MIGRATION_COLUMNS.items():
            if column not in existing:
                conn.execute(statement)

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        conn = self.connect()
        with self._lock:
            cur = conn.execute(sql, params)
            conn.commit()
            return cur

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        conn = self.connect()
        with self._lock:
            return list(conn.execute(sql, params).fetchall())

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def reset(self) -> None:
        """Drop and recreate the table. Used by tests only."""
        self.execute("DROP TABLE IF EXISTS analyses")
        conn = self.connect()
        with self._lock:
            conn.executescript(SCHEMA)
            self._migrate(conn)
            conn.commit()
