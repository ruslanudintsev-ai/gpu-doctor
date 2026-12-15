"""Privacy redaction helpers for human and machine readable output."""

from __future__ import annotations

import re
from typing import Optional
from urllib.parse import urlparse

_URL_RE = re.compile(r"https?://[^\s`'\")\]]+")


def redact_url(url: Optional[str]) -> str:
    parsed = urlparse(url or "")
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://<redacted>"
    return "<redacted>"


def redact_urls(text: str) -> str:
    """Replace URLs embedded in free-form text with scheme://<redacted>."""

    def replace(match: re.Match) -> str:
        candidate = match.group(0)
        return redact_url(candidate)

    return _URL_RE.sub(replace, text)
