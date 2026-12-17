"""Dataset-agnostic measurements of visible task contents. Never reads provenance."""
from collections import Counter
from hashlib import sha256
import json
from math import log2

from reverseie.dataset.exporting.observable import observable_sample

from .contracts import ComplexityResult, ComplexityVector, METRIC_NAMES, MetricResult, OBSERVABLE_VERSION, unavailable
from . import measurement_metrics as metrics
from .observable_gold import parse_gold, atomic_values
from .observable_matching import align_values, evidence_groups, MATCHING_VERSION, GROUP_VERSION


def analyze_observable(sample, schema_stats=None) -> ComplexityResult:
    task = observable_sample(sample)
    results = {code: unavailable("candidate_set_not_observable") for code in ("C_A", "C_Q")}
    evidence_audit = {}
    try:
        table = parse_gold(task.gold)
    except ValueError as exc:
        for code in ("C_E", "C_D", "C_M", "C_O", "C_S"):
            results[code] = unavailable(str(exc))
        if task.header_mode == "fixed_header":
            results["C_S"] = MetricResult(0.0, {"header_type": "fixed_header"})
    else:
        units = atomic_values(table)
        results["C_O"] = MetricResult(log2(1 + len(units)), {
            "gold_record_count": len(table.rows), "gold_atomic_unit_count": len(units),
            "source": "visible_gold_cells"})
        if task.header_mode == "open_header" and not table.fields:
            results["C_S"] = unavailable("missing_gold_schema")
        elif (task.header_mode == "open_header" and schema_stats is not None
              and schema_stats.to_dict().get("field_namespace") != "observable_gold"):
            results["C_S"] = unavailable("incompatible_schema_reference_namespace")
        else:
            results["C_S"] = metrics.schema_uncertainty(task.header_mode, task.domain, table.fields, schema_stats)
        spans, matches = align_values(task.input, units)
        reasons = Counter(item["reason"] for item in matches if item["reason"])
        evidence_audit = {"atomic_units": matches, "matching_version": MATCHING_VERSION,
                          "grouping_version": GROUP_VERSION, "failure_counts": dict(reasons),
                          "gold_atomic_unit_count": len(units),
                          "located_atomic_unit_count": sum(item["reason"] is None for item in matches)}
        if spans is None:
            reason = "gold_value_ambiguous" if reasons.get("gold_value_ambiguous") else "gold_value_missing"
            for code in ("C_E", "C_D", "C_M"):
                results[code] = unavailable(reason, failure_counts=dict(reasons))
        else:
            groups, boundaries = evidence_groups(task.input, spans)
            evidence_audit["group_boundaries"] = boundaries
            results["C_E"] = (metrics.evidence_dispersion(groups, len(units)) if groups is not None
                               else unavailable("evidence_crosses_group_boundary"))
            results["C_D"] = (metrics.evidence_distance(spans, len(task.input)) if spans
                               else MetricResult(0.0, {"evidence_spans": [], "normalized_positions": []}))
            row_indices = [u["row_index"] for u in units]
            # A single occurrence shared by distinct Gold rows is not record identity.
            overlapping = any(row_indices[i] != row_indices[j] and max(a, c) < min(b, d)
                              for i, (a, b) in enumerate(spans)
                              for j, (c, d) in enumerate(spans[:i]))
            if overlapping:
                results["C_M"] = unavailable("shared_evidence_between_gold_records")
            elif len(set(row_indices)) != len(table.rows):
                results["C_M"] = unavailable("missing_gold_record_evidence")
            else:
                results["C_M"] = metrics.record_mixing([f"gold_row:{i}" for i in row_indices], spans, len(task.input))
        if len(table.rows) <= 1:
            results["C_M"] = MetricResult(None, {"status": "not_applicable",
                "reason": "single_gold_record" if table.rows else "no_gold_records",
                "gold_record_count": len(table.rows)})
    audit = {code: {"status": "available" if result.value is not None else "unavailable", **result.audit}
             for code, result in results.items()}
    visible = {"input": task.input, "instruction": task.instruction, "gold": task.gold,
               "domain": task.domain, "header_mode": task.header_mode}
    audit["input"] = {"mode": "observable", "visible_task_sha256": sha256(json.dumps(
        visible, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf8")).hexdigest(),
        "text_sha256": sha256(task.input.encode("utf8")).hexdigest(),
        "domain": task.domain, "schema_field_namespace": "observable_gold"}
    audit["observable_evidence"] = evidence_audit
    return ComplexityResult(OBSERVABLE_VERSION, ComplexityVector(*(results[c].value for c in METRIC_NAMES)), audit)
