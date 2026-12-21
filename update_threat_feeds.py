"""Manually update local phishing URL feeds.

No URL entered by an end user is fetched. Run this administrative script on a
trusted machine; only exact URLs are stored and matched by the scanner.
Downloads and decompression are bounded to reduce resource-exhaustion risk.
"""
from __future__ import annotations

import argparse
import bz2
import csv
import io
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests

from threat_intel import FEED_PATH, canonical_url

OPENPHISH_URL = "https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt"
PHISHTANK_URL = "https://data.phishtank.com/data/{key}/online-valid.csv.bz2"
USER_AGENT = "PhishGuard-FeedUpdater/1.1 (+manual-admin-update)"
CHUNK_SIZE = 64 * 1024
MAX_OPENPHISH_BYTES = 10 * 1024 * 1024
MAX_PHISHTANK_COMPRESSED_BYTES = 60 * 1024 * 1024
MAX_PHISHTANK_DECOMPRESSED_BYTES = 512 * 1024 * 1024
MAX_URL_LENGTH = 4096


def _download_bounded(
    session: requests.Session,
    url: str,
    *,
    max_bytes: int,
    timeout: tuple[int, int],
) -> bytes:
    """Download a response with both Content-Length and streaming size checks."""
    with session.get(
        url,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"},
        stream=True,
    ) as response:
        response.raise_for_status()
        content_length = response.headers.get("Content-Length")
        if content_length:
            try:
                declared_length = int(content_length)
            except ValueError:
                declared_length = None
            if declared_length is not None and declared_length > max_bytes:
                raise ValueError(f"Feed exceeds the {max_bytes:,}-byte download limit.")
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Feed exceeded the {max_bytes:,}-byte download limit.")
            chunks.append(chunk)
        if total == 0:
            raise ValueError("The feed provider returned an empty response.")
        return b"".join(chunks)


def fetch_openphish(session: requests.Session) -> dict[str, dict]:
    content = _download_bounded(
        session, OPENPHISH_URL, max_bytes=MAX_OPENPHISH_BYTES, timeout=(10, 45)
    )
    entries: dict[str, dict] = {}
    for raw_line in content.decode("utf-8-sig", errors="replace").splitlines():
        if len(raw_line) > MAX_URL_LENGTH:
            continue
        url = canonical_url(raw_line)
        if url:
            entries[url] = {"sources": ["OpenPhish community feed"]}
    if not entries:
        raise ValueError("OpenPhish response contained no valid URL indicators; previous cache was preserved.")
    return entries


def fetch_phishtank(session: requests.Session, app_key: str) -> dict[str, dict]:
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", app_key):
        raise ValueError("PHISHTANK_APP_KEY has an unexpected format; expected 8–128 letters, digits, '_' or '-'.")
    url = PHISHTANK_URL.format(key=quote(app_key, safe=""))
    compressed = _download_bounded(
        session, url, max_bytes=MAX_PHISHTANK_COMPRESSED_BYTES, timeout=(10, 60)
    )
    entries: dict[str, dict] = {}
    decompressed_bytes = 0
    csv.field_size_limit(MAX_URL_LENGTH + 1024)
    with bz2.BZ2File(io.BytesIO(compressed), mode="rb") as bz_file:
        with io.TextIOWrapper(bz_file, encoding="utf-8-sig", errors="replace", newline="") as text_file:
            reader = csv.DictReader(text_file)
            if not reader.fieldnames or not {"url", "verified", "online"}.issubset(set(reader.fieldnames)):
                raise ValueError("PhishTank feed did not contain the expected url/verified/online columns.")
            for row in reader:
                # Bound decompressed input as well as compressed response size.
                decompressed_bytes += sum(len(str(value).encode("utf-8", "replace")) for value in row.values() if value is not None)
                if decompressed_bytes > MAX_PHISHTANK_DECOMPRESSED_BYTES:
                    raise ValueError("PhishTank feed exceeded the decompressed-size limit.")
                if row.get("verified", "").strip().lower() != "yes":
                    continue
                if row.get("online", "").strip().lower() != "yes":
                    continue
                raw_url = row.get("url", "")
                if len(raw_url) > MAX_URL_LENGTH:
                    continue
                normalized = canonical_url(raw_url)
                if normalized:
                    entries[normalized] = {"sources": ["PhishTank verified online feed"]}
    if not entries:
        raise ValueError("PhishTank response contained no valid online verified URLs; previous cache was preserved.")
    return entries


def write_snapshot(entries: dict[str, dict], sources: list[str]) -> None:
    if not entries:
        raise ValueError("Refusing to replace the current cache with an empty feed snapshot.")
    fetched_at = datetime.now(timezone.utc).isoformat()
    for item in entries.values():
        item["last_seen_at"] = fetched_at
    payload = {
        "schema_version": 1,
        "fetched_at": fetched_at,
        "sources": sources,
        "entry_count": len(entries),
        "entries": entries,
        "matching_policy": "exact canonical URL only; no domain-wide matching",
    }
    FEED_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = FEED_PATH.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    temp.replace(FEED_PATH)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openphish", action="store_true", help="Fetch the OpenPhish community feed (non-commercial use restrictions apply).")
    parser.add_argument("--phishtank", action="store_true", help="Fetch PhishTank online-valid feed; requires PHISHTANK_APP_KEY.")
    args = parser.parse_args()
    if not args.openphish and not args.phishtank:
        parser.error("Select --openphish and/or --phishtank.")

    session = requests.Session()
    fetched: dict[str, dict] = {}
    sources: list[str] = []
    try:
        if args.openphish:
            print("Fetching OpenPhish community feed...", flush=True)
            fetched.update(fetch_openphish(session))
            sources.append("OpenPhish community feed")
        if args.phishtank:
            key = os.environ.get("PHISHTANK_APP_KEY", "").strip()
            if not key:
                raise RuntimeError("Set PHISHTANK_APP_KEY before using --phishtank.")
            print("Fetching PhishTank feed...", flush=True)
            for url, item in fetch_phishtank(session, key).items():
                merged = set(fetched.get(url, {}).get("sources", [])) | set(item.get("sources", []))
                fetched[url] = {"sources": sorted(merged)}
            sources.append("PhishTank verified online feed")
        write_snapshot(fetched, sources)
    except requests.RequestException as exc:
        print(f"Network/feed error: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, EOFError) as exc:
        print(f"Feed update failed: {exc}", file=sys.stderr)
        return 2
    finally:
        session.close()

    print(f"Saved {len(fetched):,} exact URL indicators to {FEED_PATH}")
    print("The cache is replaced by this update snapshot. Run --openphish and --phishtank together to include both sources.")
    print("Note: OpenPhish community feed terms restrict use to non-commercial purposes. Review source terms before using or redistributing feed data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
