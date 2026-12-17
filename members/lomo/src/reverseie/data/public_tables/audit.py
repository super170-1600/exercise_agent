"""Deterministic schema / IE-suitability audit for public tables.

All rules are structural heuristics on column values and names only. No LLM
scoring, no ML inference. Reuses ``reverseie.data.diversity.stable_fingerprint``
for the schema-family fingerprint.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from reverseie.data.diversity import stable_fingerprint

from .models import ColumnDetail, SchemaReport

_ID_NAME_RE = re.compile(
    r"(?<![a-z0-9])(?:id|uid|index|key|code|number|no|identifier|sku|vin|account)(?![a-z0-9])"
)
_GROUP_NAME_RE = re.compile(
    r"(?<![a-z0-9])(?:id|uid|station|site|product|student|machine|course|user|customer|worker|"
    r"region|city|country|category|type|class|gender|department|team|group|"
    r"date|month|day|hour|year|week|time)(?![a-z0-9])"
)
_DATE_NAME_RE = re.compile(
    r"(?<![a-z0-9])(?:date|time|year|month|day|hour|week|timestamp|datetime)(?![a-z0-9])"
)
_DATE_VALUE_RE = re.compile(
    r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?$"
    r"|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}$"
    r"|^\d{1,2}:\d{2}(?::\d{2})?$"
)

_HIGH_CARD_RATIO = 0.8
_LOW_CARD_UNIQUE = 20
_CATEGORICAL_MAX_UNIQUE = 30


def _is_missing(value: str, missing_symbols: set[str]) -> bool:
    return value is None or value == "" or value in missing_symbols


def _try_numeric(values: Iterable[str]) -> str | None:
    seen = False
    all_int = True
    for v in values:
        if v is None or v.strip() == "":
            continue
        seen = True
        s = v.strip()
        try:
            float(s)
        except (TypeError, ValueError):
            return None
        if all_int:
            # "1" -> int; "1.0"/"1e3" -> float (int() rejects the decimal/exponent)
            try:
                int(s)
            except (TypeError, ValueError):
                all_int = False
    if not seen:
        return None
    return "int" if all_int else "float"


def _try_boolean(values: Iterable[str]) -> bool:
    true = {"1", "true", "t", "yes", "y"}
    false = {"0", "false", "f", "no", "n"}
    seen = False
    for v in values:
        if v is None or v.strip() == "":
            continue
        seen = True
        if v.strip().lower() not in (true | false):
            return False
    return seen


def infer_dtype(name: str, values: list[str], missing_symbols: set[str]) -> str:
    non_missing = [v for v in values if not _is_missing(v, missing_symbols)]
    if not non_missing:
        return "empty"
    num = _try_numeric(non_missing)
    if num is not None:
        return num
    if _try_boolean(non_missing):
        return "boolean"
    if _DATE_NAME_RE.search(name.lower()) or any(_DATE_VALUE_RE.match(v.strip()) for v in non_missing[:1000]):
        return "datetime"
    unique = len(set(non_missing))
    if unique <= _CATEGORICAL_MAX_UNIQUE:
        return "categorical"
    return "text"


def classify_columns(
    columns: list[dict],
) -> dict[str, list[str]]:
    """Classify canonical column names using name + dtype + cardinality heuristics."""
    ids: list[str] = []
    categoricals: list[str] = []
    numerics: list[str] = []
    datetimes: list[str] = []
    high_card: list[str] = []
    low_card: list[str] = []
    grouping: list[str] = []
    selectors: list[str] = []

    for col in columns:
        name = col["name"]
        dtype = col["dtype"]
        unique = col["unique_count"]
        non_missing = col["non_missing_count"]
        ratio = (unique / non_missing) if non_missing else 0.0
        lower = name.lower()

        if dtype in ("int", "float"):
            numerics.append(name)
        elif dtype == "datetime":
            datetimes.append(name)
        elif dtype == "categorical":
            categoricals.append(name)

        if ratio >= _HIGH_CARD_RATIO:
            high_card.append(name)
        if unique <= _LOW_CARD_UNIQUE and dtype not in ("empty",):
            low_card.append(name)

        if _ID_NAME_RE.search(lower) and (ratio >= 0.5 or dtype in ("int",)):
            ids.append(name)

        is_grouping = (
            (_GROUP_NAME_RE.search(lower) and 2 <= unique <= 200)
            or (dtype == "categorical" and unique >= 2)
        )
        if is_grouping:
            grouping.append(name)
            selectors.append(name)

    return {
        "candidate_identifier_columns": ids,
        "categorical_columns": categoricals,
        "numeric_columns": numerics,
        "datetime_columns": datetimes,
        "high_cardinality_columns": high_card,
        "low_cardinality_columns": low_card,
        "possible_grouping_columns": grouping,
        "possible_selector_columns": selectors,
    }


def build_schema_report(
    dataset_key: str,
    header: list[str],
    rows: list[list[str]],
    column_mapping: list[dict],
    missing_symbols: set[str] | None = None,
) -> SchemaReport:
    missing_symbols = missing_symbols or {""}

    # transpose rows -> columns
    n_cols = len(header)
    col_values: list[list[str]] = [[] for _ in range(n_cols)]
    for row in rows:
        # guard against ragged rows
        for i in range(n_cols):
            col_values[i].append(row[i] if i < len(row) else "")

    mapping_by_canonical = {m["canonical_column"]: m["original_column"] for m in column_mapping}

    columns_detail: list[ColumnDetail] = []
    for i, name in enumerate(header):
        values = col_values[i]
        missing = sum(1 for v in values if _is_missing(v, missing_symbols))
        non_missing = [v for v in values if not _is_missing(v, missing_symbols)]
        unique = len(set(non_missing))
        dtype = infer_dtype(name, values, missing_symbols)
        # deterministic example values: first 3 distinct non-missing
        examples: list = []
        seen = set()
        for v in non_missing:
            if v not in seen:
                seen.add(v)
                examples.append(v)
            if len(examples) >= 3:
                break

        columns_detail.append(
            ColumnDetail(
                name=name,
                original_name=str(mapping_by_canonical.get(name, name)),
                dtype=dtype,
                missing_count=missing,
                missing_ratio=(missing / len(values)) if values else 0.0,
                unique_count=unique,
                example_values=examples,
            )
        )

    # feed a lightweight dict view to the classifier
    col_meta = [
        {
            "name": c.name,
            "dtype": c.dtype,
            "unique_count": c.unique_count,
            "non_missing_count": sum(1 for v in col_values[i] if not _is_missing(v, missing_symbols)),
        }
        for i, c in enumerate(columns_detail)
    ]
    classes = classify_columns(col_meta)

    return SchemaReport(
        dataset_key=dataset_key,
        rows=len(rows),
        columns=n_cols,
        columns_detail=columns_detail,
        candidate_identifier_columns=classes["candidate_identifier_columns"],
        categorical_columns=classes["categorical_columns"],
        numeric_columns=classes["numeric_columns"],
        datetime_columns=classes["datetime_columns"],
        high_cardinality_columns=classes["high_cardinality_columns"],
        low_cardinality_columns=classes["low_cardinality_columns"],
        possible_grouping_columns=classes["possible_grouping_columns"],
        possible_selector_columns=classes["possible_selector_columns"],
    )


def schema_fingerprint(canonical_columns: Iterable[str]) -> str:
    """Deterministic schema-family fingerprint: hash of sorted canonical columns."""
    return stable_fingerprint({"columns": sorted(canonical_columns)})


def ie_suitability(report: SchemaReport) -> dict[str, bool]:
    """Deterministic IE-suitability labels from structure only."""
    has_grouping = bool(report.possible_grouping_columns)
    has_categorical = bool(report.categorical_columns)
    has_numeric = bool(report.numeric_columns)
    has_datetime = bool(report.datetime_columns)

    good_for_base = report.rows >= 50 and report.columns >= 3
    good_for_multirow = (
        report.rows >= 100
        and has_grouping
        and (has_datetime or has_categorical)
    )
    good_for_competition = (
        report.rows >= 100
        and has_grouping
        and has_numeric
        and has_categorical
    )
    good_for_open_header = (
        report.columns >= 8
        and len(report.numeric_columns) + len(report.categorical_columns) + len(report.datetime_columns) >= 4
    )

    return {
        "good_for_base": good_for_base,
        "good_for_multirow": good_for_multirow,
        "good_for_competition": good_for_competition,
        "good_for_open_header": good_for_open_header,
    }
