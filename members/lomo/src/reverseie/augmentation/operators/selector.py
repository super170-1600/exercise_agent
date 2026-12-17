from __future__ import annotations

from .models import GeneratedCandidate


def level_for_score(score: float, q33: float, q66: float) -> str:
    return "low" if score <= q33 else "medium" if score <= q66 else "high"


def select_candidate(candidates: list[GeneratedCandidate], target_level: str, q33: float, q66: float, max_high_direct_cue_rate: float = 0.5) -> GeneratedCandidate | None:
    eligible = [candidate for candidate in candidates if candidate.fact_valid and candidate.pattern_filter.get("passed") and candidate.tsc and candidate.tsc.get("score_mean") is not None]
    for candidate in eligible:
        candidate.tsc["level"] = level_for_score(candidate.tsc["score_mean"], q33, q66)
    if target_level == "high":
        eligible = [candidate for candidate in eligible if candidate.tsc["level"] == "high" and candidate.pattern_filter["direct_cue_rate"] <= max_high_direct_cue_rate]
        selected = max(eligible, key=lambda item: item.tsc["score_mean"], default=None)
    elif target_level == "medium":
        eligible = [candidate for candidate in eligible if candidate.tsc["level"] == "medium"]
        center = (q33 + q66) / 2
        selected = min(eligible, key=lambda item: abs(item.tsc["score_mean"] - center), default=None)
    elif target_level == "low":
        eligible = [candidate for candidate in eligible if candidate.tsc["level"] == "low"]
        selected = min(eligible, key=lambda item: item.tsc["score_mean"], default=None)
    else:
        raise ValueError("target_level must be low, medium, or high")
    if selected:
        selected.selected = True
    return selected
