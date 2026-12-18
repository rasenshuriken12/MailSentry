"""POST /api/analyze - full email analysis."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends

from app.api.deps import get_model
from app.ml.model_loader import EmailModel
from app.schemas.email import AnalyzeRequest
from app.schemas.prediction import AnalyzeResponse
from app.services.email_analyzer import analyze

logger = logging.getLogger(__name__)
router = APIRouter(tags=["analyze"])


@router.post("/analyze", response_model=AnalyzeResponse, summary="Analyze an email")
def analyze_email(payload: AnalyzeRequest, bundle: EmailModel = Depends(get_model)) -> dict:
    # Never log the email text: only its size, so failures stay debuggable
    # without leaking content.
    logger.info(
        "analyze request: subject_len=%d body_len=%d",
        len(payload.subject),
        len(payload.body),
    )
    return analyze(
        bundle=bundle,
        subject=payload.subject,
        body=payload.body,
        include_explanation=payload.include_explanation,
        record_history=payload.record_history,
    )
