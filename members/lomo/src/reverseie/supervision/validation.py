"""Shared checks independent of positive and negative construction."""
from typing import Any
from reverseie.core import Fact
from reverseie.core.contracts import (
    FusionContext,
    FusionSample,
    GoldLineageView,
    TaskPair,
    ValidationResult,
)
from reverseie.quality import EvidenceChecker
from reverseie.pairing.serializers import default_registry


def gold_rows(pair: TaskPair) -> tuple[dict[str, str], list[dict[str, Any]]]:
    rows = {}
    for fact in GoldLineageView.from_sequence(pair.gold_lineage):
        rows.setdefault(fact.record_key, {})[fact.surface_field] = fact.value
    aliases = {canonical: surface for surface, canonical in pair.surface_schema.items()}
    schema = {aliases[field]: field for field in pair.selected_canonical_fields}
    if len(rows) > 1:
        from .target_validation import _output_rows
        from collections import Counter
        expected = default_registry.serialize(pair.serializer, schema, list(rows.values())) if pair.serializer != "direct_json_object" else None
        if Counter(_output_rows(pair.serializer, expected)) != Counter(_output_rows(pair.serializer, pair.gold_answer)):
            raise ValueError("SUPERVISION_GOLD_LINEAGE_CONFLICT")
    elif default_registry.serialize(pair.serializer, schema, list(rows.values())) != pair.gold_answer:
        raise ValueError("SUPERVISION_GOLD_LINEAGE_CONFLICT")
    return schema, list(rows.values())


def validate_supervision(sample: FusionSample, base_pair: TaskPair) -> tuple[FusionContext, dict[str, str], list[dict[str, Any]]]:
    """Check identity, source facts, serialized Gold, and target evidence."""
    if sample.base_task_view_id != base_pair.task_view_id:
        raise ValueError("FUSION_BASE_PAIR_MISMATCH")
    context = sample.context()
    context.validate_pair(base_pair)
    if len(context.target_records) > 1:
        from .record_evidence import validate_record_evidence
        validate_record_evidence(base_pair, context, sample.input_text, sample.metadata)
    schema, rows = gold_rows(base_pair)
    checker = EvidenceChecker()
    for fact in GoldLineageView.from_sequence(base_pair.gold_lineage):
        evidence_result = checker.fact_validation_result(
            sample.input_text,
            Fact(
                "target",
                fact.record_key,
                fact.canonical_field,
                fact.value,
                fact.evidence,
            ),
            error_code="FUSION_TARGET_EVIDENCE_MISSING",
        )
        if not evidence_result.passed:
            raise ValueError(evidence_result.error_codes[0])
    if base_pair.audit_metadata.get("selection_spec") is not None:
        from reverseie.pairing.selectors.rendering import (
            validate_pair_selection, validate_selector_evidence,
        )
        validate_pair_selection(base_pair, context)
        validate_selector_evidence(base_pair, input_text=sample.input_text)
    return context, schema, rows


def supervision_validation_result(
    sample: FusionSample, base_pair: TaskPair
) -> ValidationResult:
    """Adapt expected supervision failures without hiding other exceptions."""
    try:
        context, schema, rows = validate_supervision(sample, base_pair)
    except ValueError as exc:
        code = str(exc)
        if not code.startswith(("FUSION_", "SUPERVISION_", "TASK_SPEC_")):
            raise
        return ValidationResult.from_codes(
            errors=(code,), metadata={"exception": exc}
        )
    return ValidationResult.from_codes(
        metadata={"context": context, "schema": schema, "rows": rows}
    )
