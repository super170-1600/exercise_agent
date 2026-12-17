from __future__ import annotations

import re
from collections import Counter
from typing import Any

from reverseie.complexity.fed import normalize_field_surface
from reverseie.core import ValidationError

PLACEHOLDER_RE = re.compile(r"\[\[(?:R\d+_F\d+|GOLD_\d+|COMP_\d+)\]\]")


def placeholderize_record(records: list[dict[str, Any]], selected_surfaces: dict[str, str] | None = None) -> tuple[str, dict[str, dict[str, Any]]]:
    """Render structured records with immutable cell placeholders."""
    selected_surfaces = selected_surfaces or {}
    lines, mapping = [], {}
    for record_index, record in enumerate(records):
        fields = []
        for field_index, (field, value) in enumerate(record.items()):
            placeholder = f"[[R{record_index}_F{field_index}]]"
            surface = selected_surfaces.get(field, normalize_field_surface(field))
            source = "word_bag" if field in selected_surfaces else "canonical_normalization"
            mapping[placeholder] = {"record_index": record_index, "field": field, "value": str(value), "surface_lineage": {"canonical_field": field, "selected_surface": surface, "surface_source": source, "placeholder": placeholder}}
            fields.append(f"{surface} {placeholder}")
        lines.append(f"Record {record_index + 1}: " + "; ".join(fields))
    return "\n".join(lines), mapping


def validate_placeholders(text: str, placeholder_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    expected, observed = set(placeholder_map), PLACEHOLDER_RE.findall(text)
    counts = Counter(observed)
    missing = sorted(expected - set(observed))
    introduced = sorted(set(observed) - expected)
    duplicated = sorted(key for key, count in counts.items() if count > 1)
    reasons = (["MISSING_PLACEHOLDER"] if missing else []) + (["INTRODUCED_OR_MODIFIED_PLACEHOLDER"] if introduced else []) + (["DUPLICATED_PLACEHOLDER"] if duplicated else [])
    return {"passed": not reasons, "expected_count": len(expected), "observed_count": len(observed), "missing": missing, "introduced_or_modified": introduced, "duplicated": duplicated, "reject_reasons": reasons}


def restore_placeholders(text: str, placeholder_map: dict[str, dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    validation = validate_placeholders(text, placeholder_map)
    if not validation["passed"]:
        raise ValueError("PLACEHOLDER_VALIDATION_FAILED:" + ",".join(validation["reject_reasons"]))
    parts, spans, cursor, output_length = [], [], 0, 0
    for match in PLACEHOLDER_RE.finditer(text):
        before = text[cursor:match.start()]
        parts.append(before); output_length += len(before)
        metadata = placeholder_map[match.group(0)]
        value = metadata["value"]
        start, end = output_length, output_length + len(value)
        parts.append(value); output_length = end
        spans.append({"record_index": metadata["record_index"], "field": metadata["field"], "value": value, "placeholder": match.group(0), "span_start": start, "span_end": end, "span_source": "native_placeholder", "gold_span_available": True, "surface_lineage": metadata["surface_lineage"]})
        cursor = match.end()
    parts.append(text[cursor:])
    restored = "".join(parts)
    for span in spans:
        if restored[span["span_start"]:span["span_end"]] != span["value"]:
            raise ValidationError("PLACEHOLDER_SPAN_RESTORE_MISMATCH")
    return restored, spans
