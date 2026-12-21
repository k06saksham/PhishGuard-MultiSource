"""Offline exact-URL threat-intelligence cache.

The scanner reads a local feed snapshot only. It never fetches a submitted URL.
Refresh feeds manually with update_threat_feeds.py.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from functools import lru_cache
from urllib.parse import urlsplit, urlunsplit
import ipaddress
import idna

FEED_PATH = Path(__file__).with_name("threat_feed.json")
STALE_AFTER_HOURS = 36


def _parse_time(value: str | None):
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def canonical_url(raw: str) -> str | None:
    """Canonicalize enough for exact feed matching, never broaden to a domain."""
    if not isinstance(raw, str):
        return None
    value = raw.strip()
    if not value or len(value) > 4096:
        return None
    if "://" not in value:
        value = "https://" + value
    try:
        p = urlsplit(value)
        scheme = p.scheme.lower()
        if scheme not in {"http", "https"} or not p.hostname:
            return None
        raw_host = p.hostname
        try:
            ipaddress.ip_address(raw_host)
            host = raw_host.lower()
        except ValueError:
            host = idna.encode(raw_host, uts46=True, std3_rules=True).decode("ascii").lower().rstrip(".")
        try:
            port = p.port
        except ValueError:
            return None
        if p.username is not None or p.password is not None:
            return None
        netloc = f"[{host}]" if ":" in host else host
        if port and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
            netloc += f":{port}"
        path = p.path or "/"
        # Preserve path/query case. Remove fragment because it is not sent to servers.
        return urlunsplit((scheme, netloc, path, p.query, ""))
    except (UnicodeError, ValueError, idna.IDNAError):
        return None


@lru_cache(maxsize=4)
def _load_feed_cached(path_text: str, mtime_ns: int, size: int) -> dict:
    """Cache a parsed snapshot by path and file metadata; updates invalidate it."""
    path = Path(path_text)
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and isinstance(obj.get("entries"), dict):
            return obj
    except (OSError, json.JSONDecodeError):
        return {}
    return {}


def _load_feed() -> dict:
    try:
        stat = FEED_PATH.stat()
    except OSError:
        return {}
    return _load_feed_cached(str(FEED_PATH), stat.st_mtime_ns, stat.st_size)


def get_feed_status() -> dict:
    feed = _load_feed()
    fetched_at = feed.get("fetched_at")
    when = _parse_time(fetched_at)
    age_hours = None if when is None else max(0.0, (datetime.now(timezone.utc) - when).total_seconds() / 3600)
    return {
        "available": bool(feed),
        "entries": len(feed.get("entries", {})),
        "sources": feed.get("sources", []),
        "fetched_at": fetched_at,
        "age_hours": None if age_hours is None else round(age_hours, 2),
        "stale": bool(age_hours is None or age_hours > STALE_AFTER_HOURS),
        "stale_after_hours": STALE_AFTER_HOURS,
    }


def lookup_exact_url(raw: str) -> dict | None:
    key = canonical_url(raw)
    if not key:
        return None
    feed = _load_feed()
    item = feed.get("entries", {}).get(key)
    if not item:
        return None
    status = get_feed_status()
    sources = item.get("sources", []) if isinstance(item, dict) else []
    return {
        "matched_url": key,
        "sources": sources,
        "fetched_at": feed.get("fetched_at"),
        "stale": status["stale"],
    }
