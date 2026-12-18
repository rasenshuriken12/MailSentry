"""Request and response schemas for mutation testing."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from app.schemas.email import EmailInput


class MutationRequest(EmailInput):
    mutations: list[str] | None = Field(
        default=None,
        description="Mutation keys to run. Defaults to a standard set when omitted.",
        max_length=20,
    )

    @field_validator("mutations")
    @classmethod
    def _known_mutations(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        from app.services.mutation_service import MUTATIONS

        unknown = [v for v in value if v not in MUTATIONS]
        if unknown:
            raise ValueError(
                f"Unknown mutation(s): {', '.join(unknown)}. "
                f"Available: {', '.join(sorted(MUTATIONS))}"
            )
        if not value:
            raise ValueError("At least one mutation must be selected.")
        return value


class MutationGroupOut(BaseModel):
    key: str
    label: str
    description: str
    expectation: str
    content_changing: bool


class MutationInfoOut(BaseModel):
    key: str
    label: str
    group: str
    group_label: str
    description: str
    tests: str
    content_changing: bool


class MutationCatalogOut(BaseModel):
    groups: list[MutationGroupOut]
    mutations: list[MutationInfoOut]


class MutationOriginalOut(BaseModel):
    subject: str
    body: str
    classification: str
    score: float
    spam_threshold: float
    review_threshold: float
    probability_kind: str


class MutationResultOut(BaseModel):
    mutation: MutationInfoOut
    group: str
    group_label: str
    content_changing: bool
    mutated_subject: str
    mutated_body: str
    preview: str
    preview_truncated: bool
    original_classification: str
    mutated_classification: str
    original_score: float
    mutated_score: float
    score_delta: float
    absolute_probability_change: float
    classification_changed: bool
    text_changed: bool


class PredictionConsistencyOut(BaseModel):
    stable: int
    tested: int
    ratio: str
    percent: float | None = None


class MutationGroupSummaryOut(BaseModel):
    key: str
    label: str
    description: str
    expectation: str
    content_changing: bool
    tested: int
    stable: int
    changed: int
    prediction_consistency: str
    consistency_percent: float | None = None
    mean_absolute_probability_change: float | None = None
    max_absolute_probability_change: float | None = None


class MutationSummaryOut(BaseModel):
    mutations_tested: int
    stable_predictions: int
    changed_predictions: int
    prediction_consistency: PredictionConsistencyOut
    consistency_percent: float
    max_absolute_score_delta: float
    mean_absolute_score_delta: float
    by_group: list[MutationGroupSummaryOut]


class MutationRunResponse(BaseModel):
    original: MutationOriginalOut
    results: list[MutationResultOut]
    summary: MutationSummaryOut
    groups: list[MutationGroupOut]
    interpretation: dict[str, str]
