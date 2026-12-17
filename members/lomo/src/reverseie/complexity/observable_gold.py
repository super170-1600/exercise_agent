"""Deterministic table Gold parsing. No interpretation of instructions or lineage."""
from dataclasses import dataclass
import json
import math
import re
from typing import Any


@dataclass(frozen=True)
class GoldTable:
    fields: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_gold_field")
        result[key] = value
    return result


def _markdown_cells(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    # The production serializer escapes pipes; retain backslashes otherwise.
    return [cell.replace("\\|", "|").strip() for cell in re.split(r"(?<!\\)\|", line)]


def parse_gold(gold: Any) -> GoldTable:
    """Scalar cells only; never silently flatten nested structures or lose columns."""
    if isinstance(gold, str):
        value = gold.strip()
        if value.startswith(("{", "[")):
            try:
                return parse_gold(json.loads(value, object_pairs_hook=_json_object))
            except json.JSONDecodeError as exc:
                raise ValueError("invalid_gold_json") from exc
        lines = [line for line in value.splitlines() if line.strip()]
        if len(lines) < 2 or "|" not in lines[0]:
            raise ValueError("unsupported_gold_format")
        fields, divider = _markdown_cells(lines[0]), _markdown_cells(lines[1])
        if len(divider) != len(fields) or any(not re.fullmatch(r":?-{3,}:?", s) for s in divider):
            raise ValueError("invalid_gold_markdown")
        rows = [_markdown_cells(line) for line in lines[2:]]
    elif isinstance(gold, dict):
        if set(gold) == {"columns", "rows"}:
            fields, rows = gold["columns"], gold["rows"]
            if not isinstance(fields, (list, tuple)) or not isinstance(rows, (list, tuple)):
                raise ValueError("invalid_gold_table")
        else:
            fields, rows = list(gold), [gold]
    elif isinstance(gold, (list, tuple)):
        if not gold:
            return GoldTable((), ())
        if not all(isinstance(row, dict) for row in gold):
            raise ValueError("invalid_gold_records")
        fields, rows = list(gold[0]), gold
    else:
        raise ValueError("unsupported_gold_format")
    if (any(not isinstance(f, str) or not f.strip() for f in fields)
            or len(set(fields)) != len(fields)):
        raise ValueError("invalid_gold_fields")
    normalized = []
    for row in rows:
        if isinstance(row, (list, tuple)):
            if len(row) != len(fields):
                raise ValueError("invalid_gold_row_width")
            row = dict(zip(fields, row))
        if not isinstance(row, dict) or set(row) != set(fields):
            raise ValueError("inconsistent_gold_schema")
        if any(not isinstance(v, (str, int, float, bool, type(None))) for v in row.values()):
            raise ValueError("non_atomic_gold_value")
        if any(isinstance(v, float) and not math.isfinite(v) for v in row.values()):
            raise ValueError("non_finite_gold_value")
        normalized.append(dict(row))
    return GoldTable(tuple(sorted(fields)), tuple(normalized))


def atomic_values(table: GoldTable) -> list[dict]:
    return [{"row_index": i, "field": field, "value": row[field]}
            for i, row in enumerate(table.rows) for field in table.fields
            if row[field] is not None and not (isinstance(row[field], str) and not row[field].strip())]
