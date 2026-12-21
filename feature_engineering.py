"""Safe URL parsing and deterministic URL-only feature extraction.

No DNS, WHOIS, TLS, HTTP, or other network requests are made. The first 15
features preserve the paper's original feature names/order. Extra URL-only
features are an explicitly documented extension for the deployed model.
"""
from __future__ import annotations

from collections import Counter
import ipaddress
import idna
import math
import re
from urllib.parse import urlsplit

from domain_utils import registrable_domain, subdomain_depth

BASE_FEATURE_NAMES = [
    "url_length", "num_dots", "has_at", "num_digits", "num_special",
    "has_https", "has_ip", "has_keywords", "domain_length",
    "num_subdomains", "url_entropy", "has_redirect", "OI", "DSS", "LCS",
]
EXTENDED_FEATURE_NAMES = [
    "host_entropy", "host_digit_count", "host_hyphen_count",
    "max_host_label_length", "path_length", "path_depth",
    "query_length", "query_parameter_count", "has_punycode",
    "has_non_ascii_host", "has_explicit_port", "percent_encoded_count",
]
FEATURE_NAMES = BASE_FEATURE_NAMES + EXTENDED_FEATURE_NAMES
PHISHING_KEYWORDS = (
    "login", "verify", "secure", "account", "update", "confirm",
    "banking", "signin", "password",
)
SPECIAL_CHARS = "-_?=&%#$+~"
SCHEME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*):")
SCHEME_WITH_AUTHORITY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def _candidate_for_parse(raw_url: str) -> str:
    value = raw_url.strip()
    if SCHEME_WITH_AUTHORITY_RE.match(value):
        return value
    return "//" + value


def _split_url(raw_url: str):
    try:
        return urlsplit(_candidate_for_parse(raw_url))
    except (ValueError, TypeError):
        return urlsplit("")


def _raw_hostname(raw_url: str) -> str:
    parsed = _split_url(raw_url)
    try:
        return parsed.hostname or ""
    except ValueError:
        return ""


def _hostname(raw_url: str) -> str:
    host = _raw_hostname(raw_url)
    if not host:
        return ""
    try:
        ipaddress.ip_address(host)
        return host.lower().rstrip(".")
    except ValueError:
        pass
    try:
        # UTS #46 processing is more consistent for modern IDNs than Python's
        # legacy built-in IDNA 2003 codec. STD3 rules reject invalid DNS labels.
        return idna.encode(host, uts46=True, std3_rules=True).decode("ascii").lower().rstrip(".")
    except idna.IDNAError:
        return host.lower().rstrip(".")


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _is_ipv4(host: str) -> bool:
    try:
        return isinstance(ipaddress.ip_address(host), ipaddress.IPv4Address)
    except ValueError:
        return False


def _has_extra_double_slash(raw_url: str) -> bool:
    match = SCHEME_WITH_AUTHORITY_RE.match(raw_url)
    remainder = raw_url[match.end():] if match else raw_url
    return "//" in remainder


def _entropy(value: str) -> float:
    if not value:
        return 0.0
    counts = Counter(value)
    length = len(value)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def extract_features(raw_url: str) -> dict[str, float]:
    """Return the deployed model's deterministic URL feature vector."""
    url = str(raw_url).strip()
    lower_url = url.lower()
    parsed = _split_url(url)
    raw_host = _raw_hostname(url)
    host = _hostname(url)
    labels = [label for label in host.split(".") if label]
    depth = subdomain_depth(host)

    try:
        port = parsed.port
    except ValueError:
        port = None

    url_length = len(url)
    has_at = int("@" in url)
    num_digits = sum(ch.isdigit() for ch in url)
    num_special = sum(url.count(ch) for ch in SPECIAL_CHARS)
    has_https = int(parsed.scheme.lower() == "https")
    has_ip = int(_is_ipv4(host))  # matches the paper's IPv4 definition
    has_keywords = int(any(word in lower_url for word in PHISHING_KEYWORDS))
    domain_length = len(host)
    url_entropy = _entropy(url)
    has_redirect = int(_has_extra_double_slash(url))

    oi_signals = [has_at, has_redirect, int("%" in url), int("=" in url), int(url_length > 100)]
    obfuscation_index = sum(oi_signals) / 5.0
    dss_signals = [has_ip, int(depth > 3), int(domain_length > 30)]
    domain_suspicion = sum(dss_signals) / 3.0
    lexical_complexity = 1.0 - sum(ch.isalpha() for ch in url) / url_length if url_length else 0.0

    path = parsed.path or ""
    query = parsed.query or ""
    host_ascii = host
    host_label_lengths = [len(label) for label in labels]
    encoded_count = len(re.findall(r"%[0-9a-fA-F]{2}", url))
    raw_host_non_ascii = int(any(ord(ch) > 127 for ch in raw_host))
    path_segments = [segment for segment in path.split("/") if segment]
    query_params = 0 if not query else query.count("&") + 1

    values = {
        "url_length": float(url_length),
        "num_dots": float(url.count(".")),
        "has_at": float(has_at),
        "num_digits": float(num_digits),
        "num_special": float(num_special),
        "has_https": float(has_https),
        "has_ip": float(has_ip),
        "has_keywords": float(has_keywords),
        "domain_length": float(domain_length),
        "num_subdomains": float(depth),
        "url_entropy": float(url_entropy),
        "has_redirect": float(has_redirect),
        "OI": float(obfuscation_index),
        "DSS": float(domain_suspicion),
        "LCS": float(lexical_complexity),
        "host_entropy": float(_entropy(host_ascii)),
        "host_digit_count": float(sum(ch.isdigit() for ch in host_ascii)),
        "host_hyphen_count": float(host_ascii.count("-")),
        "max_host_label_length": float(max(host_label_lengths, default=0)),
        "path_length": float(len(path)),
        "path_depth": float(len(path_segments)),
        "query_length": float(len(query)),
        "query_parameter_count": float(query_params),
        "has_punycode": float(int("xn--" in host_ascii)),
        "has_non_ascii_host": float(raw_host_non_ascii),
        "has_explicit_port": float(int(port is not None)),
        "percent_encoded_count": float(encoded_count),
    }
    return values


def extract_feature_vector(raw_url: str) -> list[float]:
    features = extract_features(raw_url)
    return [features[name] for name in FEATURE_NAMES]


def registrable_domain_for_url(raw_url: str) -> str:
    host = _hostname(str(raw_url))
    if host:
        return registrable_domain(host)
    # Avoid assigning all malformed/no-host strings to one shared group.
    import hashlib
    return "__no_host__" + hashlib.sha256(str(raw_url).encode("utf-8", "replace")).hexdigest()


def validate_url_input(raw_url: str) -> tuple[bool, str, str]:
    """Validate URL syntax without resolving or requesting the destination."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        return False, "Enter a URL to scan.", ""
    url = raw_url.strip()
    if len(url) > 4096:
        return False, "The URL is too long (maximum 4,096 characters).", ""
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        return False, "The URL contains control characters.", ""
    if any(ch.isspace() for ch in url):
        return False, "The URL must not contain whitespace.", ""
    if "\\" in url:
        return False, "Backslashes are not accepted in URLs; use forward slashes.", ""

    explicit_scheme = SCHEME_RE.match(url)
    if explicit_scheme:
        scheme_name = explicit_scheme.group(1).lower()
        if scheme_name not in {"http", "https"}:
            return False, "Only HTTP and HTTPS URLs are supported.", ""
        if not url.lower().startswith(scheme_name + "://"):
            return False, "Use a complete http:// or https:// URL.", ""

    parsed = _split_url(url)
    try:
        port = parsed.port
    except ValueError:
        return False, "The URL contains an invalid port.", ""
    if port is not None and not (1 <= port <= 65535):
        return False, "The URL port must be between 1 and 65535.", ""
    if parsed.scheme and parsed.scheme.lower() not in {"http", "https"}:
        return False, "Only HTTP and HTTPS URLs are supported.", ""

    raw_host = _raw_hostname(url)
    host = _hostname(url)
    if not host:
        return False, "Could not identify a hostname. Enter a domain or complete URL.", ""
    if "%" in raw_host:
        return False, "Percent-encoding is not accepted in the hostname.", ""

    # Validate IP literals first, then IDNA-normalized DNS names.
    try:
        ipaddress.ip_address(host)
        return True, "", host
    except ValueError:
        pass
    if len(host) > 253:
        return False, "The hostname is too long.", ""
    labels = host.rstrip(".").split(".")
    for label in labels:
        if not label or len(label) > 63:
            return False, "The hostname contains an invalid label length.", ""
        if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", label):
            return False, "The hostname contains invalid characters or label formatting.", ""
    return True, "", host
