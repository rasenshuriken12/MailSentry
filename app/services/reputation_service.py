"""Optional domain-reputation lookup.

This module is a *disabled-by-default* integration point. Nothing is called
unless MAILSENTRY_REPUTATION_ENABLED=true and a provider URL is configured, and
even then only the domain string is sent -- never the email content, never the
body, never the subject.

It is wired but not verified against any real provider: no provider is
configured in this deployment, so the API always reports
{"status": "disabled"} and the UI shows the URL analysis as static only.
"""

from __future__ import annotations

import logging

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


def status() -> dict:
    if not settings.reputation_enabled:
        return {
            "status": "disabled",
            "reason": "No reputation provider configured (MAILSENTRY_REPUTATION_ENABLED is false).",
            "sends_email_content": False,
        }
    if not settings.reputation_provider_url:
        return {
            "status": "misconfigured",
            "reason": "MAILSENTRY_REPUTATION_PROVIDER_URL is empty.",
            "sends_email_content": False,
        }
    return {
        "status": "enabled",
        "reason": "Provider configured. Only the domain string is sent, on explicit request.",
        "sends_email_content": False,
        "verified": False,
    }


def lookup_domain(domain: str) -> dict:
    """Look up one domain. Returns a degraded status instead of raising."""
    current = status()
    if current["status"] != "enabled":
        return {**current, "domain": domain, "verdict": None}

    headers = {"Accept": "application/json"}
    if settings.reputation_api_key:
        headers["Authorization"] = f"Bearer {settings.reputation_api_key}"

    try:
        with httpx.Client(timeout=settings.reputation_timeout_seconds) as client:
            response = client.get(
                settings.reputation_provider_url,
                params={"domain": domain},
                headers=headers,
            )
        if response.status_code == 429:
            return {"status": "rate_limited", "domain": domain, "verdict": None,
                    "reason": "Provider rate limit reached; try again later."}
        if response.status_code >= 400:
            return {"status": "error", "domain": domain, "verdict": None,
                    "reason": f"Provider returned HTTP {response.status_code}."}
        return {"status": "ok", "domain": domain, "verdict": response.json(),
                "sends_email_content": False}
    except httpx.HTTPError as exc:
        logger.warning("Reputation lookup failed: %s", exc.__class__.__name__)
        return {"status": "error", "domain": domain, "verdict": None,
                "reason": f"Provider unreachable ({exc.__class__.__name__})."}
