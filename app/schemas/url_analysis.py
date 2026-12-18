"""Response schemas for URL analysis."""

from __future__ import annotations

from pydantic import BaseModel


class IndicatorOut(BaseModel):
    code: str
    weight: int
    label: str
    explanation: str


class UrlFindingOut(BaseModel):
    raw_url: str
    normalized_url: str
    scheme: str
    hostname: str
    registered_domain: str
    url_length: int
    path_length: int
    subdomain_count: int
    hyphen_count: int
    digit_ratio: float
    query_param_count: int
    port: int | None = None
    is_shortened: bool
    is_ip_literal: bool
    uses_punycode: bool
    has_userinfo: bool
    suspicious_tld: bool
    has_encoded_characters: bool
    risk_score: int
    risk_level: str
    indicators: list[IndicatorOut] = []
    parse_error: str | None = None
    limitations: list[str] = []


class UrlSummaryOut(BaseModel):
    url_count: int
    high_risk_count: int
    medium_risk_count: int
    max_risk_score: int
    component_score: int
    domains: list[str] = []
    unparseable_count: int = 0
    limitations: list[str] = []


class UrlAnalysisOut(BaseModel):
    urls: list[UrlFindingOut] = []
    summary: UrlSummaryOut


class UrlAnalyzeResponse(BaseModel):
    url_analysis: UrlAnalysisOut
    limitations: list[str] = []
