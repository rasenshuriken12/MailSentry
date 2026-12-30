"""Application configuration.

Every value can be overridden with an environment variable so that the same
code runs in development, in tests, and on a locked-down deployment.
No secret is ever read here except the optional reputation-provider key,
which is only ever used server-side (never sent to the browser).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    return Path(raw).expanduser() if raw else default


@dataclass(frozen=True)
class Settings:
    app_name: str = "MailSentry"
    version: str = "2.0.0"
    build_stamp: str = "build 2026-12-17T16:10Z"

    # Filesystem
    artifact_dir: Path = field(default_factory=lambda: _env_path("MAILSENTRY_ARTIFACT_DIR", BASE_DIR / "artifacts"))
    models_dir: Path = field(default_factory=lambda: _env_path("MAILSENTRY_MODELS_DIR", BASE_DIR / "models"))
    data_dir: Path = field(default_factory=lambda: _env_path("MAILSENTRY_DATA_DIR", BASE_DIR / "data"))
    database_path: Path = field(default_factory=lambda: _env_path("MAILSENTRY_DB_PATH", Path("/tmp/mailsentry.db") if os.getenv("VERCEL") else BASE_DIR / "storage" / "mailsentry.db"))

    # Input limits (bytes/chars) - enforced by Pydantic schemas and the API layer.
    max_subject_chars: int = field(default_factory=lambda: _env_int("MAILSENTRY_MAX_SUBJECT_CHARS", 400))
    max_body_chars: int = field(default_factory=lambda: _env_int("MAILSENTRY_MAX_BODY_CHARS", 40_000))
    max_urls_per_email: int = field(default_factory=lambda: _env_int("MAILSENTRY_MAX_URLS_PER_EMAIL", 50))

    # History / privacy
    history_enabled: bool = field(default_factory=lambda: _env_bool("MAILSENTRY_HISTORY_ENABLED", True))
    store_email_content: bool = field(default_factory=lambda: _env_bool("MAILSENTRY_STORE_EMAIL_CONTENT", True))
    store_subject_preview: bool = field(default_factory=lambda: _env_bool("MAILSENTRY_STORE_SUBJECT_PREVIEW", True))
    subject_preview_chars: int = field(default_factory=lambda: _env_int("MAILSENTRY_SUBJECT_PREVIEW_CHARS", 80))
    history_max_rows: int = field(default_factory=lambda: _env_int("MAILSENTRY_HISTORY_MAX_ROWS", 5_000))

    # Uncertainty region defaults, used only when the artifact carries no tuned values.
    fallback_spam_threshold: float = 0.90
    fallback_review_threshold: float = 0.55

    # Optional domain-reputation provider. Disabled unless explicitly configured.
    reputation_enabled: bool = field(default_factory=lambda: _env_bool("MAILSENTRY_REPUTATION_ENABLED", False))
    reputation_provider_url: str = field(default_factory=lambda: os.getenv("MAILSENTRY_REPUTATION_PROVIDER_URL", ""))
    reputation_api_key: str = field(default_factory=lambda: os.getenv("MAILSENTRY_REPUTATION_API_KEY", ""))
    reputation_timeout_seconds: float = 5.0

    @property
    def model_path(self) -> Path:
        return self.models_dir / "spam_model.pkl"

    @property
    def vectorizer_path(self) -> Path:
        return self.models_dir / "tfidf_vectorizer.pkl"

    @property
    def metadata_path(self) -> Path:
        return self.models_dir / "model_metadata.pkl"

    @property
    def eda_path(self) -> Path:
        return self.artifact_dir / "eda.json"

    @property
    def comparison_path(self) -> Path:
        return self.artifact_dir / "model_comparison.json"

    @property
    def metrics_path(self) -> Path:
        return self.artifact_dir / "metrics.json"

    @property
    def model_info_path(self) -> Path:
        return self.artifact_dir / "model_info.json"

    @property
    def dataset_path(self) -> Path:
        return self.data_dir / "enron_spam_data.csv"


settings = Settings()
