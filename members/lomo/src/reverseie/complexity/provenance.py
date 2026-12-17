"""Strict adapters for existing lineage and optional final-text atomic evidence."""
from collections import Counter
from hashlib import sha256
from typing import Any

from .measurement_metrics import nonempty


def text_digest(text: str) -> str:
    return sha256(text.encode("utf8")).hexdigest()


def atomic_evidence(text: str, metadata: dict, records: dict | None,
                    selected_fields: list[str] | tuple[str, ...]) -> tuple[list[dict] | None, str | None]:
    """Offsets are exclusive-end Python character offsets, bound to final text.

    One entry per populated (record, field). Completeness is checked against the
    renderer's selected fields, not inferred from record-level quoted passages.
    """
    if not metadata:
        return None, "missing_record_provenance"
    if not isinstance(metadata, dict):
        return None, "invalid_record_provenance"
    if metadata.get("text_sha256") != text_digest(text):
        return None, "evidence_text_hash_mismatch"
    facts = metadata.get("facts")
    if not isinstance(facts, list) or records is None or not selected_fields:
        return None, "invalid_record_provenance"
    if (len(set(selected_fields)) != len(selected_fields)
            or any(field not in row for row in records.values() for field in selected_fields)):
        return None, "incomplete_record_fields"
    expected = {(key, f) for key, row in records.items() for f in selected_fields
                if f in row and nonempty(row[f])}
    found = set()
    for fact in facts:
        if not isinstance(fact, dict):
            return None, "invalid_record_provenance"
        key = (fact.get("record_key"), fact.get("canonical_field"))
        if not all(isinstance(k, str) for k in key) or key not in expected or key in found:
            return None, "invalid_atomic_fact_identity"
        found.add(key)
        start, end = fact.get("start"), fact.get("end")
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text)
                or not isinstance(fact.get("evidence"), str)
                or text[start:end] != fact["evidence"]
                or "value" not in fact or fact["value"] != records[key[0]][key[1]]):
            return None, "invalid_atomic_fact_evidence"
    if found != expected:
        return None, "incomplete_atomic_fact_provenance"
    if {k[0] for k in found} != set(records):
        return None, "missing_record_atomic_facts"
    return facts, None


def gold_evidence(pair, facts: list[dict] | None, *, explicit_error: str | None = None) -> dict[str, Any]:
    gold = [f for f in pair.gold_lineage if nonempty(f["value"])]
    identities = [(f["record_key"], f["canonical_field"]) for f in gold]
    if explicit_error:
        return {"count": len(gold), "groups": None, "spans": None, "reason": explicit_error}
    if facts is not None:
        by_key = {(f["record_key"], f["canonical_field"]): f for f in facts}
        if not set(identities) <= set(by_key):
            return {"count": len(gold), "groups": None, "spans": None,
                    "reason": "missing_gold_evidence_provenance"}
        chosen = [by_key[key] for key in identities]
        groups = None
        group_source = None
        for label in ("fragment_id", "clause_id", "sentence_id", "source_fragment_id"):
            if all(isinstance(f.get(label), str) and f[label] for f in chosen):
                groups, group_source = [f[label] for f in chosen], label
                break
        return {"count": len(gold), "groups": groups, "group_source": group_source,
                "spans": [(f["start"], f["end"]) for f in chosen],
                "source": "atomic_evidence"}
    # Existing gold evidence is already record/field-bound. Exact unique literal
    # alignment is deterministic; repeated/absent quotations are never guessed.
    spans = []
    shared = Counter(f.get("evidence") for f in gold)
    for fact in gold:
        quote = fact.get("evidence")
        if not isinstance(quote, str) or not quote or shared[quote] != 1:
            return {"count": len(gold), "groups": None, "spans": None,
                    "reason": "ambiguous_or_missing_gold_evidence"}
        start = pair.canonical_text.find(quote)
        if start < 0 or pair.canonical_text.find(quote, start + 1) >= 0:
            return {"count": len(gold), "groups": None, "spans": None,
                    "reason": "missing_evidence_offsets" if start < 0 else "ambiguous_evidence_offsets"}
        spans.append((start, start + len(quote)))
    return {"count": len(gold), "groups": [] if not gold else None, "spans": spans,
            "source": "gold_lineage_unique_exact_literal", "group_source": None}
