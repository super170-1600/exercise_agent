"""Shared helpers for the dataset-specific adapters.

All parsing returns every cell as a verbatim string; no type coercion, no
missing-value imputation, no column dropping happens here.
"""

from __future__ import annotations

import csv
import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AdapterResult:
    """What an adapter produces: the parsed table plus the raw files it wrote."""

    header: list[str]
    rows: list[list[str]]
    missing_symbols: set[str] = field(default_factory=lambda: {""})
    raw_files: list[Path] = field(default_factory=list)
    source_url: str | None = None
    name: str | None = None


def _decode_text(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def parse_csv_text(text: str, delimiter: str = ",") -> tuple[list[str], list[list[str]]]:
    """Parse CSV text into ``(header, data_rows)`` with verbatim string cells."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    header = next(reader, None)
    if header is None:
        raise ValueError("empty CSV: no header row")
    return header, [row for row in reader if row]


def read_zip_csv(
    zip_bytes: bytes,
    member: str | None = None,
    pred=None,
    delimiter: str = ",",
) -> tuple[list[str], list[list[str]]]:
    """Read one CSV member out of a zip archive as verbatim ``(header, rows)``."""
    zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    names = [n for n in zf.namelist() if not n.endswith("/")]
    if member is not None:
        chosen = member
    elif pred is not None:
        matches = [n for n in names if pred(n)]
        if not matches:
            raise ValueError(f"no zip member matches predicate; members={names!r}")
        chosen = matches[0]
    else:
        csv_names = [n for n in names if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError(f"no .csv member in zip; members={names!r}")
        chosen = csv_names[0]
    return parse_csv_text(_decode_text(zf.read(chosen)), delimiter=delimiter)
