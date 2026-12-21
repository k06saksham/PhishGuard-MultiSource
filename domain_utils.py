"""Offline Public Suffix List helpers used for features and group-safe evaluation.

The bundled list is a snapshot of Mozilla's Public Suffix List. It is used only
for domain parsing/grouping, never as a reputation or allow/deny list.
"""
from __future__ import annotations

import ipaddress
from functools import lru_cache
from pathlib import Path

PSL_PATH = Path(__file__).with_name("public_suffix_list.dat")


@lru_cache(maxsize=1)
def _rules() -> tuple[set[str], set[str], set[str]]:
    exact: set[str] = set()
    wildcard: set[str] = set()
    exception: set[str] = set()
    try:
        lines = PSL_PATH.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = ["com", "org", "net", "edu", "gov", "uk", "co.uk", "au", "com.au", "in", "co.in"]
    for raw in lines:
        rule = raw.strip().lower()
        if not rule or rule.startswith("//"):
            continue
        if rule.startswith("!"):
            exception.add(rule[1:])
        elif rule.startswith("*."):
            wildcard.add(rule[2:])
        else:
            exact.add(rule)
    return exact, wildcard, exception


def public_suffix_length(host: str) -> int:
    """Return the number of labels in the public suffix (PSL prevailing rule)."""
    host = (host or "").lower().strip(".")
    if not host:
        return 0
    try:
        ipaddress.ip_address(host)
        return len(host.split("."))
    except ValueError:
        pass

    labels = host.split(".")
    exact, wildcard, exception = _rules()
    best = 1  # PSL implicit rule: *
    for i in range(len(labels)):
        suffix = ".".join(labels[i:])
        if suffix in exception:
            return max(1, len(labels) - i - 1)
        if suffix in exact:
            best = max(best, len(labels) - i)
        # A wildcard *.suffix consumes one label immediately before suffix.
        if i > 0 and suffix in wildcard:
            best = max(best, len(labels) - i + 1)
    return min(best, len(labels))


def registrable_domain(host: str) -> str:
    """Return eTLD+1 where possible; IPs/single-label hosts remain unchanged."""
    host = (host or "").lower().strip(".")
    if not host:
        return ""
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    labels = host.split(".")
    suffix_len = public_suffix_length(host)
    if len(labels) <= suffix_len:
        return host
    return ".".join(labels[-(suffix_len + 1):])


def subdomain_depth(host: str) -> int:
    host = (host or "").lower().strip(".")
    if not host:
        return 0
    try:
        ipaddress.ip_address(host)
        return 0
    except ValueError:
        pass
    labels = host.split(".")
    suffix_len = public_suffix_length(host)
    return max(0, len(labels) - suffix_len - 1)
