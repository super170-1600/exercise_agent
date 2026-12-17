"""Adapter for UCI 553 — Clickstream Data for Online Shopping.

The archive is a single ``.zip`` holding one semicolon-delimited ``.csv``
(plus a prose data-description ``.txt``). ``fetch_ucirepo`` cannot import it
because its ``data_url`` is absent.
"""

from __future__ import annotations

from pathlib import Path

from ..http import download_to
from ._util import AdapterResult, read_zip_csv

_SLUG = "clickstream+data+for+online+shopping"
_URL = f"https://archive.ics.uci.edu/static/public/553/{_SLUG}.zip"


def run(spec, raw_dir: Path) -> AdapterResult:
    zip_path = download_to(_URL, raw_dir / f"{_SLUG}.zip")
    header, rows = read_zip_csv(
        zip_path.read_bytes(),
        pred=lambda n: n.lower().endswith(".csv"),
        delimiter=";",
    )
    return AdapterResult(
        header=header,
        rows=rows,
        missing_symbols={""},
        raw_files=[zip_path],
        source_url=_URL,
    )
