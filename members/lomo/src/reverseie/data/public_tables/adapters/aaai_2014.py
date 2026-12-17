"""Adapter for UCI 307 — AAAI 2014 Accepted Papers.

The archive is a single ``.zip`` holding one ``.csv`` (comma-delimited, with a
header row). ``fetch_ucirepo`` cannot import it because its ``data_url`` is
absent, so the raw archive is fetched directly.
"""

from __future__ import annotations

from pathlib import Path

from ..http import download_to
from ._util import AdapterResult, read_zip_csv

_SLUG = "aaai+2014+accepted+papers"
_URL = f"https://archive.ics.uci.edu/static/public/307/{_SLUG}.zip"


def run(spec, raw_dir: Path) -> AdapterResult:
    zip_path = download_to(_URL, raw_dir / f"{_SLUG}.zip")
    header, rows = read_zip_csv(zip_path.read_bytes(), pred=lambda n: n.lower().endswith(".csv"))
    return AdapterResult(
        header=header,
        rows=rows,
        missing_symbols={""},
        raw_files=[zip_path],
        source_url=_URL,
    )
