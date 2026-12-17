"""Paired observable/oracle diagnostics, independent of model difficulty calibration."""
from collections import Counter
from math import fsum, sqrt
from statistics import fmean

from .contracts import OBSERVABLE_VERSION, VERSION

CALIBRATION_METRICS = ("C_E", "C_D", "C_M", "C_O", "C_S")


def pearson(x: list[float], y: list[float]) -> tuple[float | None, str | None]:
    if len(x) != len(y):
        raise ValueError("CORRELATION_LENGTH_MISMATCH")
    if len(x) < 2:
        return None, "insufficient_paired_samples"
    mx, my = fmean(x), fmean(y)
    dx, dy = [v - mx for v in x], [v - my for v in y]
    vx, vy = fsum(v * v for v in dx), fsum(v * v for v in dy)
    if vx == 0 or vy == 0:
        return None, "constant_series"
    return max(-1.0, min(1.0, fsum(a * b for a, b in zip(dx, dy)) / sqrt(vx * vy))), None


def average_ranks(values: list[float]) -> list[float]:
    order, ranks = sorted(range(len(values)), key=values.__getitem__), [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        rank = (i + 1 + j) / 2
        for index in order[i:j]:
            ranks[index] = rank
        i = j
    return ranks


def compare_results(sample_id: str, observable, oracle) -> dict:
    if observable.version != OBSERVABLE_VERSION or oracle.version != VERSION:
        raise ValueError("CALIBRATION_MODE_MISMATCH")
    obs, prov = observable.metrics.to_dict(), oracle.metrics.to_dict()
    values = {}
    for code in CALIBRATION_METRICS:
        a, b = obs[code], prov[code]
        comparable = a is not None and b is not None
        reason = None
        if comparable and code == "C_M":
            comparable = observable.audit[code].get("record_count") == oracle.audit[code].get("record_count")
            if not comparable:
                reason = "gold_only_vs_all_source_record_scope"
        values[code] = {"observable": a, "oracle": b,
                        "absolute_error": abs(a - b) if a is not None and b is not None else None,
                        "comparable": comparable, "scope_reason": reason,
                        "observable_reason": observable.audit[code].get("reason"),
                        "oracle_reason": oracle.audit[code].get("reason")}
    return {"sample_id": sample_id, "metrics": values}


def calibration_summary(rows: list[dict]) -> dict:
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("DUPLICATE_CALIBRATION_SAMPLE_ID")
    summary, n = {}, len(rows)
    for code in CALIBRATION_METRICS:
        values = [row["metrics"][code] for row in rows]
        obs_count = sum(v["observable"] is not None for v in values)
        oracle_count = sum(v["oracle"] is not None for v in values)
        paired = [v for v in values if v["absolute_error"] is not None]
        comparable = [v for v in paired if v["comparable"]]
        x, y = [v["observable"] for v in comparable], [v["oracle"] for v in comparable]
        p, pr = pearson(x, y)
        s, sr = pearson(average_ranks(x), average_ranks(y))
        summary[code] = {"count": n, "observable_available_count": obs_count,
            "oracle_available_count": oracle_count, "paired_count": len(paired),
            "comparable_count": len(comparable),
            "observable_coverage": obs_count / n if n else None,
            "oracle_coverage": oracle_count / n if n else None,
            "paired_coverage": len(paired) / n if n else None,
            "mean_absolute_error": fmean(v["absolute_error"] for v in comparable) if comparable else None,
            "max_absolute_error": max((v["absolute_error"] for v in comparable), default=None),
            "pearson": p, "pearson_reason": pr, "spearman": s, "spearman_reason": sr,
            "scope_exclusions": dict(Counter(v["scope_reason"] for v in paired if not v["comparable"])),
            "observable_null_reasons": dict(Counter(v["observable_reason"] for v in values if v["observable"] is None)),
            "oracle_null_reasons": dict(Counter(v["oracle_reason"] for v in values if v["oracle"] is None))}
    return {"metrics": summary, "correlation_population": "available_in_both_and_comparable_record_scope",
            "caveats": ["Evidence grouping conventions can differ (visible punctuation versus oracle clauses).",
                        "Observable schema uses visible field names; oracle may use canonical names.",
                        "Constant/insufficient paired series have null correlations, never fabricated zeros."]}
