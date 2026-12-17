"""Deterministic normalization of public tables for ReverseIE consumption.

The only transformation performed is **canonical column naming** plus a
UTF-8, no-index, single-header CSV write. Cell values are preserved verbatim
(as literal strings), so no missing-value imputation, type coercion, one-hot
encoding, category dropping, or target-column removal ever happens here.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

# A canonical name is: lowercase, alphanumeric runs preserved (this keeps unit
# letters such as ``K``, ``m``, ``s``), everything else collapsed to ``_``.
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_UNDERSCORES = re.compile(r"_+")


def canonical_column(original: str) -> str:
    """Map an original column name to a canonical, ReverseIE-safe name."""
    lowered = str(original).lower()
    # Keep ASCII letters/digits (and thereby unit semantics like K/m/s); fold
    # every other run of characters into a single underscore.
    out = _UNDERSCORES.sub("_", _NON_ALNUM.sub("_", lowered)).strip("_")
    if not out:
        out = "column"
    # A name must not start with a digit (still valid in CSV, but avoids
    # downstream key ambiguity).
    if out and out[0].isdigit():
        out = "col_" + out
    return out


def build_column_mapping(original_columns: list[str]) -> tuple[list[str], list[dict], list[str]]:
    """Return (canonical_names, mapping, warnings).

    Guarantees uniqueness: if two original columns collapse to the same
    canonical name, later ones get a ``_2`` / ``_3`` suffix and a warning is
    recorded.
    """
    used: dict[str, int] = {}
    canonical_names: list[str] = []
    mapping: list[dict] = []
    warnings: list[str] = []

    for orig in original_columns:
        base = canonical_column(orig)
        n = used.get(base, 0)
        used[base] = n + 1
        if n == 0:
            canonical = base
        else:
            canonical = f"{base}_{n + 1}"
            warnings.append(f"column name collision: {orig!r} -> {canonical!r}")

        canonical_names.append(canonical)
        mapping.append({"original_column": str(orig), "canonical_column": canonical})

    return canonical_names, mapping, warnings


def _iter_rows_text(path: Path, encoding: str | None = None):
    """Yield (header, data_rows) reading every cell as a literal string."""
    encodings = [encoding] if encoding else ["utf-8-sig", "utf-8", "latin-1"]
    last_exc: Exception | None = None
    for enc in encodings:
        try:
            with path.open("r", encoding=enc, newline="") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header is None:
                    raise ValueError("empty CSV: no header row")
                return header, list(reader)
        except UnicodeDecodeError as exc:  # try the next encoding
            last_exc = exc
            continue
    raise ValueError(f"could not decode CSV with any of {encodings}: {last_exc}")


def read_table_text(path: Path, encoding: str | None = None) -> tuple[list[str], list[list[str]]]:
    """Read a CSV into (header, rows) with all cells as verbatim strings."""
    return _iter_rows_text(path, encoding=encoding)


def write_normalized_csv(
    path: Path,
    header: list[str],
    rows: list[list[str]],
) -> None:
    """Write a UTF-8 CSV with a header, no index, verbatim cell values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def normalize_table(
    raw_path: Path,
    out_path: Path,
    encoding: str | None = None,
) -> tuple[list[str], list[dict], list[str], int]:
    """Normalize ``raw_path`` into ``out_path`` (canonical header, verbatim values).

    Returns ``(canonical_names, column_mapping, warnings, data_row_count)``.
    """
    header, rows = read_table_text(raw_path, encoding=encoding)
    canonical_names, mapping, warnings = build_column_mapping(header)
    write_normalized_csv(out_path, canonical_names, rows)
    return canonical_names, mapping, warnings, len(rows)
