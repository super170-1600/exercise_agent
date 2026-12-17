"""Cardinality and gate statistics shared by production Fusion exports."""
from collections import Counter


def fusion_statistics(pairs, rejections=()):
    pairs = list(pairs)
    rejections = list(rejections)
    audits = [p.audit_metadata.get("fusion", {}) for p in pairs]
    reasons = Counter(row["reason"] for row in rejections)
    return {
        "attempted": len(pairs) + len(rejections), "accepted": len(pairs), "rejected": len(rejections),
        "total_competition_pairs": len(pairs),
        "pair_type_counts": {kind: sum(p.audit_metadata["pair_type"] == kind for p in pairs)
                             for kind in ("single_target", "multi_target")},
        "target_count_distribution": dict(Counter(str(len(a.get("target_records", {}))) for a in audits)),
        "distractor_count_distribution": dict(Counter(str(len(a.get("context_records", []))) for a in audits)),
        "fusion_mode_distribution": dict(Counter(a.get("fusion_method", "unknown") for a in audits)),
        "reject_reason_distribution": dict(reasons),
        "warning_distribution": dict(Counter(w for a in audits for w in a.get("warnings", []))),
        "coverage_failures": sum(n for code, n in reasons.items() if "COVERAGE" in code),
        "exclusion_failures": sum(n for code, n in reasons.items() if "DISTRACTOR_LEAKAGE" in code),
        "binding_failures": sum(n for code, n in reasons.items() if "BINDING" in code or "FACT_REVIEW" in code),
        "evidence_failures": sum(n for code, n in reasons.items() if "EVIDENCE" in code),
        "unsupported_relation": sum(n for code, n in reasons.items() if "RELATION" in code),
    }
