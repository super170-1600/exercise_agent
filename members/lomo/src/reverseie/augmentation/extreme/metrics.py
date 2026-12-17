from __future__ import annotations

from itertools import combinations
from typing import Any

from .models import ExtremeCandidate


def evidence_distances(sentence_ids: list[int]) -> tuple[int, float]:
    unique = sorted(set(sentence_ids))
    if len(unique) < 2:
        return 0, 0.0
    distances = [abs(right - left) for left, right in combinations(unique, 2)]
    return max(distances), sum(distances) / len(distances)


def target_dispersion(candidate: ExtremeCandidate) -> float:
    sentence_ids = [row.sentence_id for row in candidate.evidence]
    if not sentence_ids:
        return 0.0
    spread, _ = evidence_distances(sentence_ids)
    return float(len(set(sentence_ids)) + spread + max(0, len({row.paragraph_id for row in candidate.evidence}) - 1))


def structural_components(candidate: ExtremeCandidate) -> dict[str, float]:
    sentence_ids = [row.sentence_id for row in candidate.evidence]
    max_distance, _ = evidence_distances(sentence_ids)
    return {
        "open_schema": float("open_schema" in candidate.difficulty_factors),
        "cross_sentence": min(1.0, max(0, len(set(sentence_ids)) - 1) / 2),
        "long_distance": min(1.0, max_distance / 4),
        "multi_record": min(1.0, max(0, len(candidate.source_records) - 1) / 3),
        "distractor": min(1.0, len(candidate.distractors) / 3),
        "competition": float(candidate.valid_competitor_count > 0),
        "dispersion": min(1.0, target_dispersion(candidate) / 8),
    }


def structural_score(candidate: ExtremeCandidate, weights: dict[str, Any]) -> float:
    return sum(float(weights.get(name, 0.0)) * value for name, value in structural_components(candidate).items())
