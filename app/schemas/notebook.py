"""Schemas for the notebook-facing pages (dataset EDA and the model comparison)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class HistogramOut(BaseModel):
    edges: list[float]
    counts: list[int]


class FeatureProfileOut(BaseModel):
    label: str
    mean: float
    median: float
    p90: float | None = None
    max: int
    histogram: HistogramOut | None = None


class LengthFeaturesOut(BaseModel):
    spam: FeatureProfileOut
    ham: FeatureProfileOut


class ClassBalanceOut(BaseModel):
    ham: int
    spam: int
    spam_share: float
    imbalance_ratio: float


class CorrelationOut(BaseModel):
    columns: list[str]
    matrix: list[list[float]]


class TokenOut(BaseModel):
    token: str
    documents: int | None = None
    share: float | None = None
    spam_mean: float | None = None
    ham_mean: float | None = None
    diff: float | None = None


class PreprocessingOut(BaseModel):
    steps: list[str]
    example: dict[str, str]
    vocabulary_size: int


class EdaResponse(BaseModel):
    available: bool
    dataset: dict[str, Any] = {}
    class_balance: dict[str, Any] = {}
    length_features: dict[str, LengthFeaturesOut] = {}
    correlation: CorrelationOut | None = None
    top_tokens: dict[str, list[TokenOut]] = {}
    preprocessing: PreprocessingOut | None = None
    empty_state: str | None = None


class ModelRowOut(BaseModel):
    algorithm: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    train_seconds: float | None = None
    predict_seconds: float | None = None
    deployed: bool = False


class ComparisonResponse(BaseModel):
    available: bool
    generated_at: str | None = None
    dataset: dict[str, Any] = {}
    ranked_by: str | None = None
    models: list[ModelRowOut] = []
    note: str | None = None
    environment: dict[str, Any] = {}
    empty_state: str | None = None
