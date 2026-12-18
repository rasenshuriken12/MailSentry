"""URL and domain analysis.

Strictly static: we parse strings. Nothing here opens, resolves, fetches,
pings or otherwise touches a URL. Findings are *heuristics*, not threat
intelligence, and the response says so on every URL.

Every indicator has an explicit weight and a human-readable explanation so the
score can be audited. The weights are a documented heuristic prior; they are
not learned, and the UI must not present them as verified risk.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from urllib.parse import unquote, urlsplit

URL_RE = re.compile(
    r"""(?xi)
    (?:
        (?:https?|hxxps?|ftp)://[^\s<>"'`\)\]\}]*
      | www\.[^\s<>"'`\)\]\}]+
      | (?<![@\w.])(?:[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?\.)+
        (?:com|net|org|info|biz|xyz|top|click|link|live|online|site|shop|store|icu|monster|rest|cyou|sbs|cfd|ru|cn|su|tk|ml|ga|gq|pw|cc|ws|tv|io|co|in|uk|de|fr|br|au|jp|za|ae|ng|pk|bd|np|lk|ke|za)
        \b(?:/[^\s<>"'`\)\]\}]*)?
    )
    """
)

TRAILING_PUNCT = ".,;:!?)]}'\">"

# Tokenised / spaced-out links: "http : / / www . example . com", "www . site . com".
# Mailing-list archives, some clients and deliberate obfuscation all produce this
# shape. Instead of a second, backtracking-prone regex we build a cheap
# punctuation-collapsed copy of the text and run the same URL_RE over it.
COLLAPSE_CHARS_RE = re.compile(r"[ \t]{0,3}([.:/@])[ \t]{0,3}")
COLLAPSE_HYPHEN_RE = re.compile(r"[ \t]{0,3}-[ \t]{0,3}")


def collapse_spaced_punctuation(text: str) -> str:
    out = COLLAPSE_CHARS_RE.sub(r"\1", text)
    return COLLAPSE_HYPHEN_RE.sub("-", out)


KNOWN_TLDS = {
    "com", "net", "org", "info", "biz", "xyz", "top", "click", "link", "live",
    "online", "site", "shop", "store", "icu", "monster", "rest", "cyou", "sbs",
    "cfd", "ru", "cn", "su", "tk", "ml", "ga", "gq", "pw", "cc", "ws", "tv",
    "io", "co", "in", "uk", "de", "fr", "br", "au", "jp", "za", "ae", "ng",
    "pk", "bd", "np", "lk", "ke", "us", "ca", "nl", "it", "es", "se", "no",
    "dk", "fi", "pl", "cz", "gr", "pt", "ie", "il", "mx", "ar", "cl", "sg",
    "hk", "my", "id", "th", "vn", "ph", "kr", "tw", "sa", "eg", "gov", "edu",
    "app", "dev", "ai", "me", "ly", "to", "gg", "sh", "cloud", "email", "tech",
}

SCHEME_URL_RE = re.compile(r"(?i)^(https?|hxxps?|ftp)://([^/?#]+)(.*)$")


def trim_to_known_tld(url: str) -> str:
    """Drop trailing labels that are not a known TLD.

    Needed after punctuation collapsing, which can glue the sentence period and
    the next word onto a URL ("...hotmail.com" + ".love").
    """
    match = SCHEME_URL_RE.match(url)
    if not match:
        return url
    scheme, host, rest = match.groups()
    labels = host.split(".")
    while len(labels) > 2 and labels[-1].lower() not in KNOWN_TLDS:
        labels.pop()
    return f"{scheme}://{'.'.join(labels)}{rest}"


SHORTENER_HOSTS = {
    "bit.ly", "bitly.com", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
    "buff.ly", "adf.ly", "rebrand.ly", "cutt.ly", "shorturl.at", "rb.gy",
    "tiny.cc", "lnkd.in", "trib.al", "s.id", "x.co", "v.gd", "soo.gd",
    "clck.ru", "shorte.st", "bc.vc", "shrtco.de", "bl.ink", "t.ly",
}

SUSPICIOUS_TLDS = {
    "zip", "mov", "xyz", "top", "click", "link", "live", "online", "site",
    "shop", "icu", "monster", "rest", "cyou", "sbs", "cfd", "tk", "ml", "ga",
    "gq", "pw", "cc", "ws", "su", "biz", "info",
}

TWO_LEVEL_SUFFIXES = {
    "co.in", "co.uk", "org.uk", "ac.uk", "gov.uk", "co.jp", "ne.jp", "or.jp",
    "com.au", "net.au", "org.au", "co.nz", "co.za", "com.br", "com.mx",
    "co.ke", "com.sg", "com.hk", "com.my", "co.id", "com.pk", "com.bd",
    "com.np", "com.lk", "co.th", "com.tr", "com.ua", "co.il", "com.ar",
}

FREE_MAIL_HOSTS = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com",
    "mail.ru", "yandex.ru", "protonmail.com", "gmx.com", "zoho.com",
}

LIMITATION_TEXT = (
    "Static string inspection only: the link was not opened, resolved or "
    "looked up in any threat-intelligence service. A structural finding is "
    "not proof of malice, and a clean structure is not proof of safety."
)


@dataclass
class Indicator:
    code: str
    weight: int
    label: str
    explanation: str

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "weight": self.weight,
            "label": self.label,
            "explanation": self.explanation,
        }


@dataclass
class UrlFinding:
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
    port: int | None
    is_shortened: bool
    is_ip_literal: bool
    uses_punycode: bool
    has_userinfo: bool
    suspicious_tld: bool
    has_encoded_characters: bool
    risk_score: int
    risk_level: str
    indicators: list[Indicator] = field(default_factory=list)
    parse_error: str | None = None
    limitations: list[str] = field(default_factory=lambda: [LIMITATION_TEXT])

    def as_dict(self) -> dict:
        return {
            "raw_url": self.raw_url,
            "normalized_url": self.normalized_url,
            "scheme": self.scheme,
            "hostname": self.hostname,
            "registered_domain": self.registered_domain,
            "url_length": self.url_length,
            "path_length": self.path_length,
            "subdomain_count": self.subdomain_count,
            "hyphen_count": self.hyphen_count,
            "digit_ratio": self.digit_ratio,
            "query_param_count": self.query_param_count,
            "port": self.port,
            "is_shortened": self.is_shortened,
            "is_ip_literal": self.is_ip_literal,
            "uses_punycode": self.uses_punycode,
            "has_userinfo": self.has_userinfo,
            "suspicious_tld": self.suspicious_tld,
            "has_encoded_characters": self.has_encoded_characters,
            "risk_score": self.risk_score,
            "risk_level": self.risk_level,
            "indicators": [i.as_dict() for i in self.indicators],
            "parse_error": self.parse_error,
            "limitations": self.limitations,
        }


def _strip_trailing(url: str) -> str:
    out = url.strip().strip("<>\"'`")
    while out and out[-1] in TRAILING_PUNCT:
        # keep a closing paren if the URL opened one (e.g. wikipedia links)
        if out[-1] == ")" and out.count("(") >= out.count(")"):
            break
        out = out[:-1]
    return out


def extract_urls(text: str, limit: int = 50) -> list[str]:
    """Extract candidate URLs from free text, de-duplicated, order preserved."""
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()

    def add(candidate: str) -> None:
        candidate = _strip_trailing(candidate)
        if len(candidate) < 4:
            return
        key = candidate.lower()
        if key in seen:
            return
        seen.add(key)
        found.append(candidate)

    for match in URL_RE.finditer(text):
        add(match.group(0))
        if len(found) >= limit:
            return found

    collapsed = collapse_spaced_punctuation(text)
    if collapsed != text:
        for match in URL_RE.finditer(collapsed):
            candidate = match.group(0)
            # Only trust the collapsed pass when the match carries an explicit
            # scheme or a www. marker; otherwise "that . in" would become a host.
            if not re.match(r"(?i)^(?:https?|hxxps?)://|^www\.", candidate):
                continue
            add(trim_to_known_tld(candidate))
            if len(found) >= limit:
                return found

    return found


def _refang(url: str) -> tuple[str, bool]:
    """Turn hxxp:// and [.] back into a parseable URL; report whether we did."""
    defanged = False
    out = url
    lowered = out.lower()
    for scheme in ("hxxps://", "hxxp://", "hxxps:", "hxxp:"):
        if lowered.startswith(scheme):
            out = "http" + ("s" if "s://" in scheme or "s:" in scheme else "") + "://" + out[len(scheme):]
            defanged = True
            break
    if "[.]" in out or "(.)" in out:
        out = out.replace("[.]", ".").replace("(.)", ".")
        defanged = True
    return out, defanged


def _registered_domain(hostname: str) -> str:
    if not hostname:
        return ""
    try:
        ipaddress.ip_address(hostname)
        return hostname
    except ValueError:
        pass
    labels = hostname.split(".")
    if len(labels) <= 2:
        return hostname
    last_two = ".".join(labels[-2:])
    if last_two in TWO_LEVEL_SUFFIXES and len(labels) >= 3:
        return ".".join(labels[-3:])
    return last_two


def analyze_url(url: str) -> UrlFinding:
    raw = _strip_trailing(url)
    parsed_text, was_defanged = _refang(raw)
    if "://" not in parsed_text:
        parsed_text = "http://" + parsed_text.lstrip("/")

    indicators: list[Indicator] = []
    parse_error: str | None = None

    try:
        parts = urlsplit(parsed_text)
        hostname = (parts.hostname or "").lower()
        port = parts.port
    except ValueError as exc:
        parts = None
        hostname = ""
        port = None
        parse_error = f"Could not parse as a URL: {exc.__class__.__name__}."

    scheme = (parts.scheme.lower() if parts else "") or "none"
    if scheme not in {"http", "https"}:
        scheme = scheme or "none"

    if not hostname:
        finding = UrlFinding(
            raw_url=raw,
            normalized_url=parsed_text,
            scheme=scheme,
            hostname="",
            registered_domain="",
            url_length=len(raw),
            path_length=0,
            subdomain_count=0,
            hyphen_count=0,
            digit_ratio=0.0,
            query_param_count=0,
            port=None,
            is_shortened=False,
            is_ip_literal=False,
            uses_punycode=False,
            has_userinfo=False,
            suspicious_tld=False,
            has_encoded_characters=False,
            risk_score=0,
            risk_level="unknown",
            indicators=[],
            parse_error=parse_error or "No hostname could be extracted, so no domain checks were possible.",
        )
        return finding

    path = parts.path or ""
    query = parts.query or ""
    registered = _registered_domain(hostname)
    labels = [l for l in hostname.split(".") if l]
    subdomain_count = max(0, len(labels) - len(registered.split("."))) if registered else 0
    digits = sum(ch.isdigit() for ch in hostname)
    digit_ratio = round(digits / len(hostname), 3) if hostname else 0.0
    query_param_count = len([p for p in query.split("&") if p]) if query else 0

    is_ip = False
    try:
        ipaddress.ip_address(hostname)
        is_ip = True
    except ValueError:
        is_ip = False

    tld = labels[-1] if labels else ""
    suspicious_tld = tld in SUSPICIOUS_TLDS or registered.endswith(tuple("." + t for t in SUSPICIOUS_TLDS))

    if is_ip:
        indicators.append(Indicator(
            "ip_literal_host", 25, "IP address instead of a domain name",
            "The link points at a bare IP address. Legitimate senders almost always use a named domain.",
        ))
    if registered in SHORTENER_HOSTS:
        indicators.append(Indicator(
            "url_shortener", 18, "Link shortener",
            "The destination is hidden behind a shortener. Shorteners are common in legitimate marketing too, so this is context, not proof.",
        ))
    if any(label.startswith("xn--") for label in labels):
        indicators.append(Indicator(
            "punycode_host", 20, "Punycode / internationalised domain",
            "The hostname uses punycode, which can render as look-alike characters for a well-known brand.",
        ))
    if parts.username or parts.password:
        indicators.append(Indicator(
            "userinfo_in_url", 22, "Credentials embedded before the host",
            "Text before '@' in the URL can disguise the real destination in some clients.",
        ))
    if scheme == "http":
        indicators.append(Indicator(
            "no_https", 8, "Plain HTTP",
            "The link does not use HTTPS. Many bulk-mail links are still plain HTTP, so treat this as weak evidence.",
        ))
    if was_defanged:
        indicators.append(Indicator(
            "defanged_url", 12, "Deliberately defanged link",
            "The link was written as hxxp or with [.] to avoid auto-linking. Typical in threat reports, and in evasion.",
        ))
    if len(raw) > 120:
        indicators.append(Indicator(
            "very_long_url", 12, "Very long URL",
            f"The URL is {len(raw)} characters. Long URLs are often used to push the real destination out of view.",
        ))
    elif len(raw) > 75:
        indicators.append(Indicator(
            "long_url", 7, "Long URL",
            f"The URL is {len(raw)} characters.",
        ))
    if subdomain_count >= 4:
        indicators.append(Indicator(
            "deep_subdomain_chain", 14, "Deep subdomain chain",
            f"{subdomain_count} subdomain levels before the registered domain '{registered}'. Brand names are often pushed into subdomains.",
        ))
    elif subdomain_count == 3:
        indicators.append(Indicator(
            "many_subdomains", 8, "Several subdomains",
            f"{subdomain_count} subdomain levels before '{registered}'.",
        ))
    if hostname.count("-") >= 3:
        indicators.append(Indicator(
            "hyphenated_host", 9, "Heavily hyphenated hostname",
            f"The hostname contains {hostname.count('-')} hyphens, a common pattern in look-alike domains.",
        ))
    if digit_ratio > 0.25 and not is_ip:
        indicators.append(Indicator(
            "digit_heavy_host", 8, "Digit-heavy hostname",
            f"{int(digit_ratio * 100)}% of the hostname characters are digits.",
        ))
    if suspicious_tld:
        indicators.append(Indicator(
            "suspicious_tld", 12, f"High-abuse top-level domain (.{tld})",
            "This TLD is disproportionately used in bulk spam. Plenty of legitimate sites use it as well.",
        ))
    if port is not None and port not in (80, 443):
        indicators.append(Indicator(
            "nonstandard_port", 10, "Non-standard port",
            f"The URL specifies port {port}.",
        ))
    if query_param_count >= 5:
        indicators.append(Indicator(
            "many_query_params", 6, "Many query parameters",
            f"{query_param_count} query parameters, often used for per-recipient tracking or redirect chaining.",
        ))
    if re.search(r"%[0-9a-fA-F]{2}", parsed_text):
        indicators.append(Indicator(
            "percent_encoded", 5, "Percent-encoded characters",
            "The URL contains encoded characters, which can obscure the real path.",
        ))
    if registered in FREE_MAIL_HOSTS:
        indicators.append(Indicator(
            "free_mail_domain", 5, "Free webmail domain as link target",
            "Links pointing at a free webmail domain rather than a company site are unusual in legitimate corporate mail.",
        ))
    if unquote(path).count("@") >= 1:
        indicators.append(Indicator(
            "at_sign_in_path", 6, "Encoded '@' in the path",
            "An '@' inside the path is a common trick to make a URL look like an address.",
        ))

    score = min(100, sum(i.weight for i in indicators))
    if score >= 55:
        level = "high"
    elif score >= 25:
        level = "medium"
    else:
        level = "low"

    return UrlFinding(
        raw_url=raw,
        normalized_url=parsed_text,
        scheme=scheme,
        hostname=hostname,
        registered_domain=registered,
        url_length=len(raw),
        path_length=len(path),
        subdomain_count=subdomain_count,
        hyphen_count=hostname.count("-"),
        digit_ratio=digit_ratio,
        query_param_count=query_param_count,
        port=port,
        is_shortened=registered in SHORTENER_HOSTS,
        is_ip_literal=is_ip,
        uses_punycode=any(label.startswith("xn--") for label in labels),
        has_userinfo=bool(parts.username or parts.password),
        suspicious_tld=suspicious_tld,
        has_encoded_characters=bool(re.search(r"%[0-9a-fA-F]{2}", parsed_text)),
        risk_score=score,
        risk_level=level,
        indicators=indicators,
        parse_error=parse_error,
    )


def analyze_text(subject: str, body: str, limit: int = 50) -> dict:
    """Analyse every URL in an email. Returns per-URL findings plus a summary."""
    combined = f"{subject or ''}\n{body or ''}"
    urls = extract_urls(combined, limit=limit)
    findings = [analyze_url(u) for u in urls]
    scores = [f.risk_score for f in findings if f.risk_level != "unknown"]
    max_score = max(scores) if scores else 0
    high = sum(1 for f in findings if f.risk_level == "high")
    medium = sum(1 for f in findings if f.risk_level == "medium")
    domains = sorted({f.registered_domain for f in findings if f.registered_domain})

    return {
        "urls": [f.as_dict() for f in findings],
        "summary": {
            "url_count": len(findings),
            "high_risk_count": high,
            "medium_risk_count": medium,
            "max_risk_score": max_score,
            "component_score": max_score,
            "domains": domains[:20],
            "unparseable_count": sum(1 for f in findings if f.parse_error),
            "limitations": [LIMITATION_TEXT],
        },
    }
