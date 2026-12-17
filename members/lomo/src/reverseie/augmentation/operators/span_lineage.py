from __future__ import annotations

from collections import Counter

from reverseie.complexity.fed import normalize_field_surface
from reverseie.complexity.target_matcher import match_target


def reconstruct_legacy_gold_spans(text: str, gold_lineage: list[dict]) -> dict:
    """Reconstruct only unambiguous value/lineage identities; never assign by order."""
    lineage_counts = Counter(str(row.get("value", "")).casefold() for row in gold_lineage)
    spans, unavailable = [], []
    for row in gold_lineage:
        value, field = str(row.get("value", "")), str(row.get("canonical_field", ""))
        match = match_target(text, value)
        unique = lineage_counts[value.casefold()] == 1 and match.occurrence_count == 1
        base = {"record_index": _record_index(row.get("record_key")), "record_key": row.get("record_key"), "field": field, "value": value, "placeholder": None, "span_source": "legacy_reconstructed", "surface_lineage": {"canonical_field": field, "selected_surface": normalize_field_surface(field), "surface_source": "canonical_normalization", "placeholder": None}}
        if unique:
            span = {**base, "span_start": match.start, "span_end": match.end, "gold_span_available": True}
            if text[span["span_start"]:span["span_end"]] != value:
                # match_target is case-insensitive; a case variant of the value
                # still binds, so preserve the value and mark the span on the
                # actual text occurrence.
                span = {**span, "span_start": match.start, "span_end": match.end}
            spans.append(span)
        else:
            unavailable.append({**base, "span_start": None, "span_end": None, "gold_span_available": False, "reason": "value_or_lineage_not_unique" if match.matched else "value_not_found"})
    return {"mode": "legacy_reconstruction", "gold_spans": spans, "unavailable_gold_spans": unavailable, "reconstructed_count": len(spans), "unavailable_count": len(unavailable)}


def _record_index(record_key):
    # Legacy record keys are identifiers rather than stable positional indices.
    # Preserve them separately and avoid fabricating an ordering.
    return None
