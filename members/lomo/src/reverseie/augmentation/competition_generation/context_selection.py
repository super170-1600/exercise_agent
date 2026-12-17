"""Joint, deterministic selection of source-backed competition contexts."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import json
import random
from typing import Any, Iterable


PROFILES = {"random", "partial_overlap", "cross_selector_overlap"}


@dataclass(frozen=True)
class ContextSelectionResult:
    context_records: list[dict[str, Any]]
    metadata: dict[str, Any]


def _stable_key(row: dict[str, Any], source_index: int, seed_material: str) -> str:
    payload = json.dumps([seed_material, source_index, row], ensure_ascii=False,
                         sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _shared_fields(target, candidate, fields, excluded):
    return tuple(field for field in fields if field not in excluded
                 and target.get(field) == candidate.get(field))


def _selector_pattern(target, candidate, selector_fields):
    return tuple(target.get(field) == candidate.get(field) for field in selector_fields)


def minimal_unique_selector_size(target, contexts, selector_fields):
    for size in range(1, len(selector_fields) + 1):
        for subset in itertools.combinations(selector_fields, size):
            if not any(all(row.get(field) == target.get(field) for field in subset)
                       for row in contexts):
                return size
    return None


def _actual_profile(patterns, shared, selector_count):
    matched = {index for pattern in patterns for index, value in enumerate(pattern) if value}
    proper = all(any(pattern) and not all(pattern) for pattern in patterns)
    distinct = len(set(patterns)) == len(patterns)
    if selector_count > 1 and len(matched) == selector_count and proper and distinct:
        return "cross_selector_overlap"
    if any(pattern for pattern in patterns if any(pattern)) or any(shared):
        return "partial_overlap"
    return "random"


def select_context_pair(target, candidates: Iterable[dict[str, Any]], source_table,
                        selector_fields, *, count=2,
                        requested_profile="cross_selector_overlap", random_seed=0,
                        stable_id="", overlap_fields=(), excluded_fields=()):
    if requested_profile not in PROFILES:
        raise ValueError("COMPETITION_PROFILE_INVALID")
    if type(random_seed) is not int:
        raise ValueError("COMPETITION_RANDOM_SEED_INVALID")
    candidates = list(candidates)
    if count == 0:
        return ContextSelectionResult([], _metadata(target, [], selector_fields,
            overlap_fields, excluded_fields, requested_profile, "random", "zero_context_count"))
    if len(candidates) < count:
        raise ValueError("FUSION_CONTEXT_UNAVAILABLE:NO_COMPATIBLE_DISTRACTOR_ROW")
    seed_material = f"{stable_id}|{random_seed}|{requested_profile}"
    indexed = [(source_table.index(row), row) for row in candidates]
    # Use combinations so the score reflects complementary patterns across the pair.
    combinations = list(itertools.combinations(indexed, count))
    random.Random(int(hashlib.sha256(seed_material.encode()).hexdigest()[:16], 16)).shuffle(combinations)

    def score(combo):
        rows = [row for _, row in combo]
        patterns = [_selector_pattern(target, row, selector_fields) for row in rows]
        shared = [_shared_fields(target, row, overlap_fields, set(excluded_fields)) for row in rows]
        coverage = len({i for pattern in patterns for i, value in enumerate(pattern) if value})
        distinct_patterns = len(set(patterns))
        proper_collisions = sum(any(p) and not all(p) for p in patterns)
        shared_count = sum(len(value) for value in shared)
        stable = tuple(_stable_key(row, index, seed_material) for index, row in combo)
        if requested_profile == "cross_selector_overlap":
            return (coverage == len(selector_fields) and len(selector_fields) > 1,
                    proper_collisions, coverage, distinct_patterns, shared_count, stable)
        if requested_profile == "partial_overlap":
            return (bool(coverage or shared_count), coverage, shared_count,
                    distinct_patterns, stable)
        return (stable,)

    chosen = max(combinations, key=score)
    rows = [row for _, row in chosen]
    patterns = [_selector_pattern(target, row, selector_fields) for row in rows]
    shared = [_shared_fields(target, row, overlap_fields, set(excluded_fields)) for row in rows]
    actual = _actual_profile(patterns, shared, len(selector_fields))
    allowed = {"cross_selector_overlap": 2, "partial_overlap": 1, "random": 0}
    fallback = None if allowed[actual] >= allowed[requested_profile] else (
        f"{requested_profile}_unavailable_used_{actual}")
    return ContextSelectionResult(rows, _metadata(
        target, rows, selector_fields, overlap_fields, excluded_fields,
        requested_profile, actual, fallback))


def _metadata(target, rows, selector_fields, overlap_fields, excluded_fields,
              requested, actual, fallback):
    patterns = [_selector_pattern(target, row, selector_fields) for row in rows]
    shared = [_shared_fields(target, row, overlap_fields, set(excluded_fields)) for row in rows]
    collision_fields = tuple(field for index, field in enumerate(selector_fields)
                             if any(pattern[index] for pattern in patterns))
    return {
        "competition_profile": actual,
        "requested_profile": requested,
        "actual_profile": actual,
        "fallback_reason": fallback,
        "selector_field_count": len(selector_fields),
        "selector_collision_fields": list(collision_fields),
        "selector_coverage": len(collision_fields),
        "target_context_shared_fields": [list(value) for value in shared],
        "shared_field_count": sum(len(value) for value in shared),
        "context_pair_patterns": [
            {field: match for field, match in zip(selector_fields, pattern)}
            for pattern in patterns
        ],
        "minimal_unique_selector_size": minimal_unique_selector_size(
            target, rows, selector_fields),
    }
