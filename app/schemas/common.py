"""Model, history, health and error schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ModelStatusOut(BaseModel):
    loaded: bool
    version: str | None = None
    trained_at: str | None = None
    calibrated: bool | None = None
    spam_threshold: float | None = None
    review_threshold: float | None = None
    dataset_rows: int | None = None
    test_f1: float | None = None
    reason: str | None = None


class ModelInfoResponse(BaseModel):
    status: ModelStatusOut
    info: dict[str, Any]
    thresholds: dict[str, Any]
    reputation: dict[str, Any]


class ModelMetricsResponse(BaseModel):
    available: bool
    metrics: dict[str, Any]
    empty_state: str | None = None


class HistoryItemOut(BaseModel):
    """List row. Deliberately carries no body: the list stays small."""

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
    has_content: bool = False
    content_stored: str


class HistoryDetailOut(HistoryItemOut):
    """Detail view: adds the stored original subject and body (read-only)."""

    subject: str = ""
    body: str = ""


class HistoryResponse(BaseModel):
    enabled: bool
    total: int
    limit: int | None = None
    offset: int | None = None
    items: list[HistoryItemOut] = []
    content_policy: str | None = None


class HistoryStatsResponse(BaseModel):
    enabled: bool
    total: int
    by_classification: dict[str, int]
    average_score: float | None = None
    recent: list[HistoryItemOut] = []
    content_policy: str | None = None


class DeleteResponse(BaseModel):
    deleted: bool
    analysis_id: str | None = None
    deleted_count: int | None = None


class ErrorDetail(BaseModel):
    code: str
    message: str
    hint: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    build: str
    model: ModelStatusOut
    history_enabled: bool
