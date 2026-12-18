"""Endpoints that expose the notebook: the dataset EDA and the 11-model benchmark."""

from __future__ import annotations

from fastapi import APIRouter

from app.ml.model_loader import read_artifact
from app.schemas.notebook import ComparisonResponse, EdaResponse

router = APIRouter(tags=["notebook"])

EDA_EMPTY = (
    "No dataset profile yet. Build it with "
    "`python -m app.ml.train_sms --data data/spam.csv --out artifacts`."
)
COMPARISON_EMPTY = (
    "No benchmark results yet. Build them with "
    "`python -m app.ml.benchmark_models --data data/spam.csv --out artifacts/model_comparison.json`."
)


@router.get("/dataset/eda", response_model=EdaResponse, summary="Dataset profile and feature distributions")
def dataset_eda() -> dict:
    eda = read_artifact("eda.json")
    if not eda:
        return {"available": False, "empty_state": EDA_EMPTY}
    return {"available": True, **eda, "empty_state": None}


@router.get("/models/comparison", response_model=ComparisonResponse, summary="The 11 classifiers from the notebook")
def model_comparison() -> dict:
    comparison = read_artifact("model_comparison.json")
    if not comparison:
        return {"available": False, "empty_state": COMPARISON_EMPTY}
    return {"available": True, **comparison, "empty_state": None}
