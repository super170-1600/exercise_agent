"""Adapter for UCI 501 — Beijing Multi-Site Air Quality.

The archive is an outer ``.zip`` containing a nested ``.zip``, which in turn
holds 12 per-site ``.csv`` files (one folder, identical header incl. a
``station`` column). The full table is the concatenation of those 12 files.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from ..http import download_to
from ._util import AdapterResult, _decode_text, parse_csv_text

_SLUG = "beijing+multi+site+air+quality+data"
_URL = f"https://archive.ics.uci.edu/static/public/501/{_SLUG}.zip"


def run(spec, raw_dir: Path) -> AdapterResult:
    zip_path = download_to(_URL, raw_dir / f"{_SLUG}.zip")
    outer = zipfile.ZipFile(zip_path)

    nested = [n for n in outer.namelist() if n.lower().endswith(".zip")]
    if not nested:
        raise ValueError(f"no nested zip inside {_SLUG}.zip; members={outer.namelist()!r}")
    inner = zipfile.ZipFile(io.BytesIO(outer.read(nested[0])))

    csv_names = sorted(n for n in inner.namelist() if n.lower().endswith(".csv"))
    if not csv_names:
        raise ValueError(f"no .csv members in nested zip; members={inner.namelist()!r}")

    header: list[str] | None = None
    rows: list[list[str]] = []
    for name in csv_names:
        cur_header, cur_rows = parse_csv_text(_decode_text(inner.read(name)))
        if header is None:
            header = cur_header
        elif cur_header != header:
            raise ValueError(f"header mismatch in {name!r}: {cur_header!r} != {header!r}")
        rows.extend(cur_rows)

    if header is None:
        raise ValueError("no data parsed from nested zip")
    return AdapterResult(
        header=header,
        rows=rows,
        missing_symbols={""},
        raw_files=[zip_path],
        source_url=_URL,
    )
