"""Model information and metrics endpoints. Read straight from the artifact."""

from __future__ import annotations

import json

from fastapi import APIRouter

from app.config import settings
from app.ml.model_loader import registry
from app.schemas.common import ModelInfoResponse, ModelMetricsResponse
from app.services import reputation_service

router = APIRouter(tags=["model"])

EMPTY_STATE = (
    "No evaluation results are available yet. Train and evaluate the model with "
    "`python -m app.ml.train --data data/enron_spam_data.csv --out artifacts`, "
    "then reload this page. Nothing is shown here until real metrics exist."
)


def _read_json(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


@router.get("/model/info", response_model=ModelInfoResponse, summary="Model card and configuration")
def model_info() -> dict:
    status = registry.status()
    info = _read_json(settings.model_info_path) or {}
    metrics = _read_json(settings.metrics_path) or {}
    return {
        "status": status,
        "info": info,
        "thresholds": metrics.get("thresholds", {}),
        "reputation": reputation_service.status(),
    }


@router.get("/model/metrics", response_model=ModelMetricsResponse, summary="Real evaluation metrics")
def model_metrics() -> dict:
    metrics = _read_json(settings.metrics_path)
    if not metrics:
        return {"available": False, "metrics": {}, "empty_state": EMPTY_STATE}
    return {"available": True, "metrics": metrics, "empty_state": None}
