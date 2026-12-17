"""Pure IE measurements. Inputs are verified metadata, never model estimates."""
from collections import Counter
from math import comb, fsum, log, log2
from typing import Any, Mapping, Sequence

from .contracts import MetricResult, unavailable


def _entropy(counts: Sequence[float]) -> float:
    total = fsum(counts)
    return -fsum((x / total) * log(x / total) for x in counts if x > 0) if total else 0.0


def candidate_ambiguity(
    targets: Mapping[str, Mapping[str, Any]],
    distractors: Sequence[Mapping[str, Any]],
    selectors: Mapping[str, Mapping[str, Any]],
) -> MetricResult:
    """Other gold targets are not distractors; average over gold targets."""
    if not targets:
        return unavailable("invalid_record_metadata")
    if set(selectors) != set(targets) or any(not s for s in selectors.values()):
        return unavailable("missing_target_selector")
    per_target = []
    for key in sorted(targets):
        target, selector = targets[key], selectors[key]
        fields = sorted(selector)
        if any(f not in target or target[f] is None or target[f] != selector[f] for f in fields):
            return unavailable("invalid_target_selector", record_key=key)
        if any(f not in row or row[f] is None for row in distractors for f in fields):
            return unavailable("missing_candidate_selector_values", record_key=key)
        scores = [1.0] + [sum(row[f] == target[f] for f in fields) / len(fields)
                          for row in distractors]
        total = fsum(scores)
        distribution = [x / total for x in scores]
        value = _entropy(scores) / log(len(scores)) if len(scores) > 1 else 0.0
        per_target.append({"record_key": key, "selector_fields": fields,
                           "selector": dict(selector), "candidate_count": len(scores),
                           "candidate_selector_values": [{f: row[f] for f in fields}
                                                         for row in [target, *distractors]],
                           "candidate_scores": scores, "candidate_distribution": distribution,
                           "candidate_record_keys": [key] + [r.get("_record_key") for r in distractors],
                           "value": value})
    return MetricResult(fsum(p["value"] for p in per_target) / len(per_target), {
        "selector_fields": sorted({f for s in selectors.values() for f in s}),
        "per_target": per_target,
        "candidate_scores": [p["candidate_scores"] for p in per_target],
        "candidate_distribution": [p["candidate_distribution"] for p in per_target],
        "aggregation": "mean", "candidate_policy": "target_plus_non_gold_distractors",
    })


def target_selection(candidate_count: int, target_count: int) -> MetricResult:
    audit = {"candidate_record_count": candidate_count, "target_record_count": target_count}
    if (type(candidate_count) is not int or type(target_count) is not int
            or candidate_count <= 0 or target_count <= 0 or target_count > candidate_count):
        return unavailable("invalid_record_metadata", **audit)
    space = comb(candidate_count, target_count)
    return MetricResult(log2(space), {**audit, "selection_space": space})


def nonempty(value: Any) -> bool:
    """Zero and False are populated cells; null, blank strings and empty containers are not."""
    return value is not None and not (isinstance(value, str) and not value.strip()) and not (
        isinstance(value, (list, tuple, dict)) and not value)


def output_cardinality(facts: Sequence[Mapping[str, Any]]) -> MetricResult:
    cells = {}
    for fact in facts:
        if not all(k in fact for k in ("record_key", "canonical_field", "value")):
            return unavailable("invalid_gold_lineage")
        key = (fact["record_key"], fact["canonical_field"])
        if key in cells:
            return unavailable("duplicate_gold_atomic_unit")
        cells[key] = fact["value"]
    if not cells:
        return unavailable("missing_gold_lineage")
    units = sum(nonempty(v) for v in cells.values())
    return MetricResult(log2(1 + units), {"gold_record_count": len({k[0] for k in cells}),
                                        "gold_atomic_unit_count": units,
                                        "source": "gold_lineage.canonical_field/value"})


def evidence_dispersion(groups: Sequence[str] | None, evidence_count: int) -> MetricResult:
    if type(evidence_count) is not int or evidence_count < 0:
        return unavailable("invalid_evidence_count")
    if evidence_count <= 1 and groups is None:
        return MetricResult(0.0, {"gold_evidence_count": evidence_count,
                                 "evidence_group_count": evidence_count, "group_counts": [],
                                 "boundary": "at_most_one_atomic_unit"})
    if groups is None or len(groups) != evidence_count or any(not g for g in groups):
        return unavailable("missing_evidence_groups", gold_evidence_count=evidence_count)
    counts = Counter(groups)
    value = _entropy(list(counts.values())) / log(evidence_count) if evidence_count > 1 else 0.0
    return MetricResult(value, {"gold_evidence_count": evidence_count,
                               "evidence_group_count": len(counts),
                               "group_counts": [{"group": k, "count": v} for k, v in sorted(counts.items())]})


def evidence_distance(spans: Sequence[tuple[int, int]] | None, text_length: int) -> MetricResult:
    if spans is None:
        return unavailable("missing_evidence_offsets")
    if type(text_length) is not int or text_length <= 0 or any(
            type(a) is not int or type(b) is not int or not 0 <= a < b <= text_length for a, b in spans):
        return unavailable("invalid_evidence_offsets")
    positions = [(a + b) / (2 * text_length) for a, b in spans]
    ordered, n = sorted(positions), len(positions)
    # Exact O(m log m) form of the pairwise absolute-distance sum.
    distance = 2 * fsum((2 * i - n + 1) * x for i, x in enumerate(ordered)) / (n * (n - 1)) if n > 1 else 0.0
    return MetricResult(distance, {"evidence_spans": [list(s) for s in spans],
                                   "normalized_positions": positions, "offset_unit": "character"})


def record_mixing(record_labels: Sequence[str] | None, spans: Sequence[tuple[int, int]] | None,
                  text_length: int) -> MetricResult:
    if record_labels is None or spans is None or not record_labels or len(record_labels) != len(spans):
        return unavailable("missing_record_provenance")
    distance = evidence_distance(spans, text_length)
    if distance.value is None:
        return unavailable("invalid_record_provenance")
    n = len(set(record_labels))
    regions = [min(n - 1, int(u * n)) for u in distance.audit["normalized_positions"]]
    rc, pc, joint = Counter(record_labels), Counter(regions), Counter(zip(record_labels, regions))
    count = len(spans)
    mutual = fsum((c / count) * log(c * count / (rc[r] * pc[p])) for (r, p), c in joint.items())
    denominator = _entropy(list(rc.values())) + _entropy(list(pc.values()))
    nmi = 2 * mutual / denominator if denominator else 1.0
    # Floating point roundoff only (not invalid metadata correction).
    value = min(1.0, max(0.0, 1 - nmi))
    return MetricResult(value, {"record_count": n, "atomic_fact_count": count,
                               "record_labels": list(record_labels), "position_regions": regions,
                               "evidence_spans": [list(s) for s in spans], "nmi": nmi,
                               "single_record_convention": "zero_mixing"})


def schema_uncertainty(header_type: str, domain: str, fields: Sequence[str], stats=None) -> MetricResult:
    if header_type == "fixed_header":
        return MetricResult(0.0, {"header_type": header_type})
    if header_type != "open_header":
        return unavailable("invalid_header_type")
    if stats is None or domain not in stats.domains:
        return unavailable("missing_schema_reference", domain=domain)
    return stats.measure(domain, fields)
