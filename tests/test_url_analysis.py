"""URL and domain analysis tests. Static only: nothing here touches the network."""

from __future__ import annotations

import pytest

from app.services.url_analyzer import analyze_text, analyze_url, extract_urls


def test_valid_url_is_parsed():
    finding = analyze_url("https://www.example.com/path/to/page")
    assert finding.hostname == "www.example.com"
    assert finding.registered_domain == "example.com"
    assert finding.scheme == "https"
    assert finding.parse_error is None
    assert finding.risk_level in {"low", "medium", "high"}
    assert finding.limitations, "every finding must carry its limitations"


def test_multiple_urls_are_all_reported():
    result = analyze_text(
        "two links", "first http://one.example.com/a then https://two.example.org/b"
    )
    assert result["summary"]["url_count"] == 2
    assert set(result["summary"]["domains"]) == {"example.com", "example.org"}


def test_url_without_hostname_is_handled():
    finding = analyze_url("http://")
    assert finding.hostname == ""
    assert finding.risk_level == "unknown"
    assert finding.parse_error


def test_shortened_url_is_flagged():
    finding = analyze_url("http://bit.ly/3xYz9")
    assert finding.is_shortened is True
    codes = {i.code for i in finding.indicators}
    assert "url_shortener" in codes


def test_ip_based_url_is_flagged():
    finding = analyze_url("http://192.168.1.1/login/verify")
    assert finding.is_ip_literal is True
    assert "ip_literal_host" in {i.code for i in finding.indicators}
    assert finding.risk_score >= 25


def test_malformed_url_does_not_raise():
    for raw in ["http://[::1", "ht!tp://bad host/", "////", "http://..", "http://-.-"]:
        finding = analyze_url(raw)
        assert finding.risk_score >= 0


def test_punycode_and_userinfo_are_flagged():
    punycode = analyze_url("http://xn--pple-43d.com/login")
    assert punycode.uses_punycode is True
    assert "punycode_host" in {i.code for i in punycode.indicators}

    userinfo = analyze_url("http://paypal.com@evil.example.net/verify")
    assert userinfo.has_userinfo is True
    assert userinfo.hostname == "evil.example.net"


def test_tokenised_spaced_url_is_reconstructed():
    """Mailing-list style 'http : / / www . site . com' is rebuilt, not missed."""
    urls = extract_urls("get your free email at http : / / www . hotmail . com")
    assert urls == ["http://www.hotmail.com"]


def test_spaced_punctuation_does_not_invent_urls():
    assert extract_urls("that . in the end we met . or . info was shared") == []


def test_structural_findings_are_not_called_malicious():
    finding = analyze_url("http://very-long-subdomain-chain-deep.example.com/a/very/long/path?x=1&y=2&z=3")
    assert finding.risk_level in {"low", "medium", "high"}
    assert "not proof of malice" in " ".join(finding.limitations)


def test_no_urls_in_clean_text():
    result = analyze_text("Meeting notes", "Nothing to click here, just a plain update.")
    assert result["summary"]["url_count"] == 0
    assert result["summary"]["component_score"] == 0


def test_url_limit_is_respected():
    body = " ".join(f"http://site{i}.example.com" for i in range(80))
    result = analyze_text("many", body, limit=5)
    assert result["summary"]["url_count"] == 5


def test_no_network_calls_in_module():
    """The analyzer must stay static: no HTTP client is imported."""
    import app.services.url_analyzer as module

    source = open(module.__file__, encoding="utf-8").read()
    for forbidden in ("import requests", "import httpx", "urllib.request", "socket."):
        assert forbidden not in source
