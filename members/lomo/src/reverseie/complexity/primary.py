"""Primary research profile; legacy measurements are not silently renamed."""
from dataclasses import replace
from collections import Counter
from math import fsum

from reverseie.dataset.exporting.observable import observable_sample
from .contracts import PRIMARY_PROFILE, PRIMARY_METRICS, LEGACY_METRICS
from .observable_gold import parse_gold
from .schema_expression import (DEFINITION_VERSION, PROVENANCE_VERSION, TIER_LEVELS,
                                instruction_schema_text, task_digest, validate_expression)


def primary_schema_audit(sample, mapper=None, *, registry=None, expression_provenance=None) -> dict:
    result = {"value": None, "status": "unavailable", "definition": "schema_canonicalization",
              "definition_version": DEFINITION_VERSION, "basis": "registry_expression_tier",
              "aggregation": "mean", "field_count": 0, "field_scores": {},
              "max_field_score": None, "tier_counts": dict.fromkeys(TIER_LEVELS, 0),
              "field_evidence": {}, "missing_fields": [],
              "legacy_measure": "schema_set_surprisal", "reason": "missing_schema_expression_reference"}
    task = observable_sample(sample)
    if mapper is None and registry is not None:
        mapper = registry.mapper(task.domain)
    if mapper is None:
        return result
    try:
        fields = parse_gold(task.gold).fields
    except ValueError as exc:
        return {**result, "reason": str(exc)}
    mapping = [mapper.inspect(field) for field in fields]
    audit = {**result, "field_count": len(fields), "reference": {"source": mapper.source, "sha256": mapper.source_sha256,
                                    "snapshot_sha256": mapper.digest}, "gold_field_mapping": mapping,
             "surface_mentions": {field: {"input": mapper.mentions(task.input, field),
                                         "instruction": mapper.mentions(task.instruction, field)}
                                  for field in fields if mapper.is_canonical(field)}}
    if not fields or any(not mapper.is_canonical(field) for field in fields):
        return {**audit, "reason": "gold_schema_not_known_canonical"}
    provenance_error, entries = None, []
    if expression_provenance is not None:
        p = expression_provenance
        if not isinstance(p, dict) or p.get("version") != PROVENANCE_VERSION:
            provenance_error = "schema_expression_provenance_invalid"
        elif p.get("visible_task_sha256") != task_digest(task) or p.get("domain") != task.domain:
            provenance_error = "schema_expression_task_mismatch"
        elif p.get("scope_preserved") is not True:
            provenance_error = "schema_expression_scope_unverified"
        elif registry is None or p.get("registry_sha256") != registry.digest:
            provenance_error = "schema_expression_registry_mismatch"
        elif not isinstance(p.get("fields"), list) or any(not isinstance(e, dict) for e in p["fields"]):
            provenance_error = "schema_expression_provenance_invalid"
        else:
            entries = p["fields"]
            if any(e.get("canonical_field") not in fields for e in entries):
                provenance_error = "schema_expression_provenance_invalid"
    evidence, scores, tiers = {}, {}, Counter()
    instruction = instruction_schema_text(task.instruction)
    for field in fields:
        explicit = [hit for hit in mapper.mentions(instruction, field)
                    if hit["text"] == field and hit["canonical_field"] == field]
        items = [e for e in entries if e.get("canonical_field") == field]
        reason = provenance_error
        # Validate supplied evidence even when a canonical name is also visible.
        if reason is None:
            reason = next((error for e in items
                           if (error := validate_expression(task, registry, mapper, e))), None)
        if reason is None and task.header_mode == "fixed_header" and explicit:
            tier = "canonical"
            evidence[field] = {"actual_tier": tier, "source": "explicit_canonical_schema",
                               "mentions": explicit, "expressions": items}
        elif reason is None and items:
            identities = {(e["actual_tier"], e["expression"]) for e in items}
            if len(identities) != 1:
                reason = "schema_expression_ambiguous"
            else:
                tier = items[0]["actual_tier"]
                evidence[field] = {"actual_tier": tier, "source": "registry_provenance", "expressions": items}
        elif reason is None:
            reason = "missing_schema_expression_provenance"
        if reason:
            evidence[field] = {"status": "unavailable", "reason": reason, "expressions": items}
        else:
            scores[field] = TIER_LEVELS[tier] / 3
            tiers[tier] += 1
            evidence[field].update(status="available", level=TIER_LEVELS[tier], score=scores[field])
    missing = [f for f in fields if f not in scores]
    audit.update(field_evidence=evidence, field_scores=scores, missing_fields=missing,
                 tier_counts={t: tiers[t] for t in TIER_LEVELS},
                 max_field_score=max(scores.values()) if not missing else None)
    if missing:
        reasons = {evidence[f]["reason"] for f in missing}
        return {**audit, "reason": next(iter(reasons)) if len(reasons) == 1 else "schema_expression_fields_unavailable"}
    return {**audit, "value": fsum(scores.values()) / len(fields), "status": "available",
            "reason": "explicit_canonical_schema" if tiers["canonical"] == len(fields) else "registry_expression_tier"}


def attach_primary(result, sample, mapper=None, *, registry=None, expression_provenance=None):
    audit = dict(result.audit)
    audit["primary"] = {"profile": PRIMARY_PROFILE, "dimensions": list(PRIMARY_METRICS),
                        "legacy_diagnostics": list(LEGACY_METRICS),
                        "C_A": {"value": result.metrics.candidate_ambiguity, **result.audit["C_A"]},
                        "C_S": primary_schema_audit(sample, mapper, registry=registry,
                                                    expression_provenance=expression_provenance)}
    return replace(result, audit=audit)
