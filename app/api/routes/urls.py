"""POST /api/analyze/urls - URL and domain analysis without the classifier."""

from __future__ import annotations

from fastapi import APIRouter

from app.schemas.email import UrlAnalyzeRequest
from app.schemas.url_analysis import UrlAnalyzeResponse
from app.services.email_analyzer import analyze_urls

router = APIRouter(tags=["urls"])


@router.post("/analyze/urls", response_model=UrlAnalyzeResponse, summary="Analyze links in an email")
def analyze_email_urls(payload: UrlAnalyzeRequest) -> dict:
    return analyze_urls(payload.subject, payload.body)
