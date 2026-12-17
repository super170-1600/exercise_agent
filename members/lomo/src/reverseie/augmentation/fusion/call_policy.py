"""Deterministic admission policy for paid Fusion candidates."""
from reverseie.core import Fact
from reverseie.generation.call_store import canonical_hash
from reverseie.quality import EvidenceChecker
from reverseie.supervision.validation import gold_rows
from reverseie.pairing.selectors.rendering import validate_pair_selection
from reverseie.task import TaskSpecification


def precheck(pair, context, policy):
    context.validate_pair(pair)
    validate_pair_selection(pair, context)
    _, rows = gold_rows(pair)
    spec = TaskSpecification.from_pair(pair)
    if context.context_records and not spec.competition_enabled:
        raise ValueError("PRECHECK_SELECTOR_REQUIRED")
    clauses = spec.target_selectors or ({spec.target_records[0]: spec.target_selector}
                                       if spec.task_type == "single_target" else {})
    for key, clause in clauses.items():
        if clause and sum(all(row.get(f) == v for f, v in clause.items())
                          for row in context.records) != 1:
            raise ValueError("PRECHECK_SELECTOR_NOT_UNIQUE")
        if not set(clause) <= set(context.selected_fields):
            raise ValueError("PRECHECK_SELECTOR_FIELD_MISSING")
    if set(context.target_record_keys) & set(context.distractor_record_keys):
        raise ValueError("PRECHECK_TARGET_DISTRACTOR_CONFLICT")
    fields = pair.selected_canonical_fields
    projections = [canonical_hash({f: row[f] for f in fields}) for row in context.records]
    if len(set(projections)) != len(projections):
        raise ValueError("PRECHECK_DUPLICATE_PROJECTION")
    if len({canonical_hash(row) for row in rows}) != len(rows):
        raise ValueError("PRECHECK_DUPLICATE_GOLD")
    excluded = set(policy.get("excluded_source_ids", []))
    keys = {pair.source_id, *context.target_record_keys, *context.distractor_record_keys}
    keys.update(context.source_lineage.get("source_ids", []))
    if keys & excluded:
        raise ValueError("PRECHECK_DEV_SOURCE_CONFLICT")
    if pair.header_type == "open_header" and set(fields) != set(context.selected_fields):
        raise ValueError("PRECHECK_OPEN_SCHEMA_INCOMPLETE")
    # Derive the realization scope from authoritative records, never model facts.
    return {
        "allowed_target_fact_set": {key: {f: row[f] for f in context.selected_fields}
                                    for key, row in context.target_records.items()},
        "full_target_schema": list(context.selected_fields),
        "forbidden_distractor_fact_set": [{f: row[f] for f in context.selected_fields}
                                          for row in context.context_records],
    }


def postcheck(pair, context, text, evidence, order, validator):
    validator.validate(pair, text)
    if len(context.target_records) > 1:
        from reverseie.supervision.record_evidence import validate_record_evidence
        validate_record_evidence(pair, context, text,
                                 {"record_evidence": evidence, "record_evidence_order": list(order)})
    if pair.audit_metadata.get("selection_spec") is not None:
        from reverseie.pairing.selectors.rendering import validate_selector_evidence
        validate_selector_evidence(pair, input_text=text)
    if pair.header_type == "open_header":
        checker = EvidenceChecker()
        selected = set(pair.selected_canonical_fields)
        for key, row in context.target_records.items():
            for field, value in row.items():
                if field.startswith("_") or field in selected:
                    continue
                if checker.is_supported(text, Fact("visible", key, field, value, str(value))):
                    raise ValueError("POST_QC_OPEN_SOURCE_VISIBLE_FIELD_OMITTED")
