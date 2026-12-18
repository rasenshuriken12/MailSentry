"""Response schemas for prediction and analysis."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel

from app.schemas.url_analysis import UrlAnalysisOut

Classification = Literal["Spam", "Legitimate", "Needs Review"]


class DecisionOut(BaseModel):
    classification: Classification
    spam_score: float
    spam_threshold: float
    review_threshold: float
    is_uncertain: bool
    probability_kind: Literal["calibrated_probability", "model_score"]
    reason: str


class PredictionOut(DecisionOut):
    text_length: int
    latency_ms: float


class ExplanationTermOut(BaseModel):
    term: str
    contribution: float
    direction: Literal["spam", "legitimate"]
    tfidf: float | None = None
    weight: str | None = None
    sources: list[str] = []


class HighlightOut(BaseModel):
    term: str
    direction: Literal["spam", "legitimate"]
    contribution: float


class ExplanationOut(BaseModel):
    method: str | None = None
    top_spam_terms: list[ExplanationTermOut] = []
    top_legitimate_terms: list[ExplanationTermOut] = []
    display_terms: list[ExplanationTermOut] = []
    highlights: list[HighlightOut] = []
    coverage_of_top_terms: float | None = None
    intercept: float | None = None
    model_version: str | None = None
    note: str | None = None
    is_heuristic: bool = False
    available: bool = True
    reason: str | None = None


class RiskFactorOut(BaseModel):
    source: str
    finding: str
    contribution: float | None = None
    explanation: str


class RiskOut(BaseModel):
    risk_score: float
    risk_band: Literal["Low", "Elevated", "High", "Critical"]
    formula: str
    weight_ml: float
    weight_url: float
    components: dict[str, float]
    factors: list[RiskFactorOut]
    validation: dict[str, Any] = {}
    bands: dict[str, int] = {}
    caveats: list[str] = []


class ModelRefOut(BaseModel):
    version: str
    trained_at: str
    calibrated: bool
    type: str


class AnalyzeResponse(BaseModel):
    analysis_id: str
    created_at: str
    model: ModelRefOut
    prediction: PredictionOut
    explanation: ExplanationOut
    url_analysis: UrlAnalysisOut
    risk: RiskOut
    text_preview: str
    limitations: list[str] = []
    disclaimer: str
