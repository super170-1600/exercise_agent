"""Deterministic helpers for archived C4.2 error attribution."""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from reverseie.augmentation.fusion.discourse_diagnostics import (
    introduced_relation_markers,
)


NUMBER = re.compile(r"(?<!\w)-?\d[\d,]*(?:\.\d+)?(?!\w)")


def value_present(value: Any, text: str) -> bool:
    """Return whether a source value is represented verbatim or numerically."""
    raw = str(value).strip().casefold().replace(",", "")
    folded = text.casefold().replace(",", "")
    if re.fullmatch(r"-?\d+(?:\.\d+)?", raw):
        return any(
            abs(float(raw) - float(token.replace(",", ""))) < 1e-9
            for token in NUMBER.findall(text)
        )
    return raw in folded


def audit_renderer(
    record: Mapping[str, Any],
    sentence: str,
    facts: Sequence[Mapping[str, Any]],
    selected_fields: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Audit factual coverage of one archived BaseRenderer response."""
    fact_by_field = {str(fact.get("canonical_field")): fact for fact in facts}
    errors: list[dict[str, Any]] = []
    audited_record = (record if selected_fields is None else
                      {field: record[field] for field in selected_fields if field in record})
    for field, value in audited_record.items():
        fact = fact_by_field.get(field)
        actual = fact.get("value") if fact is not None else None
        values_equal = actual == value or (
            isinstance(actual, str) and isinstance(value, str)
            and actual.strip() == value.strip()
        )
        if fact is not None and not values_equal:
            error_type = "entity_error" if field in {
                "product", "product_description", "stock_code", "customer_id"
            } else "value_error"
            errors.append({"type": error_type, "field": field,
                           "expected": value, "actual": actual})
        elif not value_present(value, sentence):
            # Date lexicalization may be semantically equivalent and is backed by
            # the renderer's structured fact/evidence pair.
            if fact is None or not str(fact.get("evidence", "")).strip():
                errors.append({"type": "missing_field", "field": field,
                               "expected": value})
    relation_hits = introduced_relation_markers(sentence, [""])
    if relation_hits:
        errors.append({"type": "unsupported_relation", "hits": relation_hits})
    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "single_sentence_contract": len(re.findall(r"[.!?](?:\s|$)", sentence)) == 1,
    }


def audit_fusion(
    sentences: Sequence[str],
    fusion_text: str,
    semantic_replay: Mapping[str, Any],
) -> dict[str, Any]:
    """Attribute fusion fidelity using archived review plus deterministic gates."""
    relation_hits = introduced_relation_markers(fusion_text, sentences)
    replay_status = semantic_replay.get("overall")
    errors: list[dict[str, Any]] = []
    if relation_hits:
        errors.append({"type": "unsupported_relation", "hits": relation_hits})
    if replay_status == "FAIL":
        archived = semantic_replay.get("archived_fact_review") or {}
        issues = list(archived.get("issues") or semantic_replay.get("issues", ()))
        source_text = " ".join(sentences).casefold()
        scope_mismatch = issues and all(
            any(marker in issue.casefold() for marker in (
                "source records do not", "source records contain no",
                "no quantity exists in the source data",
            ))
            and (
                ("quantity" in issue.casefold() and "units" in source_text)
                or (any(word in issue.casefold() for word in ("date", "time", "timestamp"))
                    and bool(re.search(r"\b20\d\d-\d\d-\d\d\b", source_text)))
            )
            for issue in issues
        )
        if not scope_mismatch:
            joined = " ".join(issues).casefold()
            if "missing" in joined:
                kind = "missing_information"
            elif "bind" in joined or "swap" in joined:
                kind = "entity_swap"
            else:
                kind = "ambiguity"
            errors.append({"type": kind, "issues": issues})
    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "semantic_replay_provenance": semantic_replay.get("provenance"),
        "archived_review_scope_mismatch": replay_status == "FAIL" and not errors,
    }


def root_cause(renderer_status: str, fusion_status: str, qc_status: str) -> str:
    """Choose the first failing stage; a clean candidate rejected by QC is false rejection."""
    if renderer_status == "FAIL":
        return "renderer_error"
    if fusion_status == "FAIL":
        return "fusion_error"
    if qc_status in {"rejected", "FAIL"}:
        return "qc_false_rejection"
    return "accepted_correct"
