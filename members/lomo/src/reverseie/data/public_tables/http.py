"""Standard-library HTTP download helpers for public dataset artifacts.

Downloads use the default SSL context (certificate verification enabled).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

_USER_AGENT = "reverseie-public-tables/0.1"
_TIMEOUT = 180


def download_bytes(url: str) -> bytes:
    """Download ``url`` and return the raw bytes."""
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
        return resp.read()


def download_to(url: str, path: Path) -> Path:
    """Download ``url`` to ``path`` (creating parent dirs) and return ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(download_bytes(url))
    return path
