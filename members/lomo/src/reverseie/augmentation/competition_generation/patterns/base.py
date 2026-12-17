"""Typed contract and shared selection mechanics for source-backed competition."""
import hashlib
import json
import math
import random
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any

from ..row_sampling import NaturalRowDistractorSampler

Row = dict[str, Any]


@dataclass(frozen=True)
class CompetitionSchema:
    fields: tuple[str, ...]
    target_fields: tuple[str, ...]
    entity_fields: tuple[str, ...]
    category_fields: tuple[str, ...] = ()
    tuple_fields: tuple[str, ...] = ()
    temporal_fields: tuple[str, ...] = ()
    relation_fields: tuple[str, ...] = ()  # subject, predicate, object
    schema_groups: tuple[tuple[str, ...], ...] = ()
    high_similarity: float = 0.7
    near_duplicate_similarity: float = 0.9
    entity_min_similarity: float = 0.4

    def __post_init__(self):
        groups = (self.fields, self.target_fields, self.entity_fields, self.category_fields,
                  self.tuple_fields, self.temporal_fields, self.relation_fields, *self.schema_groups)
        if any(isinstance(g, str) or not isinstance(g, (tuple, list)) or
               any(not isinstance(k, str) or not k for k in g) or len(g) != len(set(g)) for g in groups):
            raise ValueError("Schema field groups must contain unique nonempty names")
        if not self.fields or not self.target_fields or not self.entity_fields:
            raise ValueError("fields, target_fields and entity_fields are required")
        if any(not set(g) <= set(self.fields) for g in groups[1:]):
            raise ValueError("Every configured field must belong to selected schema")
        if set(self.target_fields) & set(self.entity_fields):
            raise ValueError("Entity and target fields must be disjoint")
        if self.relation_fields and len(self.relation_fields) != 3:
            raise ValueError("relation_fields must be subject, predicate, object")
        thresholds = (self.high_similarity, self.near_duplicate_similarity, self.entity_min_similarity)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in thresholds):
            raise ValueError("Similarity thresholds must lie in [0, 1]")
        if self.high_similarity > self.near_duplicate_similarity:
            raise ValueError("Near-duplicate threshold must not be below high-similarity threshold")


@dataclass(frozen=True)
class CompetitionContext:
    competition_pattern: str
    target_record: Row
    context_records: list[Row]
    difficulty_features: dict[str, float | int | None]
    metadata: dict[str, Any]
    status: str
    skip_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize input context only: no answer, error label or negative sample."""
        return asdict(self)

    # Read-only legacy names; never serialized as canonical context fields.
    @property
    def competition_type(self):
        return self.competition_pattern

    @property
    def target_candidate(self):
        return self.target_record

    @property
    def distractor_candidates(self):
        return self.context_records


def pair_features(target: Row, candidate: Row, schema: CompetitionSchema) -> dict[str, float]:
    def average(fields):
        return sum(NaturalRowDistractorSampler._similarity(target[k], candidate[k]) for k in fields) / len(fields)
    return {
        "field_overlap": len(set(target) & set(candidate)) / len(set(target) | set(candidate)),
        "value_similarity": average(schema.target_fields),
        "entity_similarity": average(schema.entity_fields),
        "row_similarity": average(schema.fields),
    }


class CompetitionPattern(ABC):
    competition_pattern: str
    ranking_feature = "value_similarity"

    def __init__(self, *, count: int = 2, difficulty_level: int = 2, seed: int = 0):
        if type(count) is not int or count < 0:
            raise ValueError("count must be a nonnegative integer")
        if type(difficulty_level) is not int or difficulty_level not in range(1, 6):
            raise ValueError("difficulty_level must be 1..5")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        self.count, self.difficulty_level, self.seed = count, difficulty_level, seed

    def prerequisites(self, schema: CompetitionSchema) -> str | None:
        return None

    @abstractmethod
    def eligible(self, target: Row, candidate: Row, schema: CompetitionSchema) -> bool:
        ...

    def pool(self, target: Row, source: list[Row], schema: CompetitionSchema) -> list[Row]:
        return source

    def generate_context(self, target_record: Row, source_table: list[Row],
                            schema: CompetitionSchema) -> CompetitionContext:
        if not isinstance(source_table, list) or any(not isinstance(r, dict) for r in source_table):
            raise ValueError("source_table must be a list of records")
        if target_record not in source_table:
            raise ValueError("Target row must belong to source table")
        if any(k not in target_record or target_record[k] is None for k in schema.fields):
            raise ValueError("Target row requires non-null selected fields")
        reason = self.prerequisites(schema)
        if self.difficulty_level >= 3 and not schema.category_fields:
            reason = reason or "ENTITY_CATEGORY_FIELDS_REQUIRED"
        ranked, seen = [], []
        if reason is None:
            for candidate in self.pool(target_record, source_table, schema):
                if candidate == target_record or candidate in seen:
                    continue
                seen.append(candidate)
                if any(k not in candidate or candidate[k] is None for k in schema.fields):
                    continue
                if self.difficulty_level >= 2 and any(type(candidate[k]) is not type(target_record[k]) for k in schema.fields):
                    continue
                if self.difficulty_level >= 3 and any(candidate[k] != target_record[k] for k in schema.category_fields):
                    continue
                if not self.eligible(target_record, candidate, schema):
                    continue
                features = pair_features(target_record, candidate, schema)
                if self.difficulty_level >= 4 and features[self.ranking_feature] < schema.high_similarity:
                    continue
                if self.difficulty_level >= 5 and features["row_similarity"] < schema.near_duplicate_similarity:
                    continue
                ranked.append((candidate, features))
        if self.difficulty_level == 1:
            # Seeded random baseline samples actual eligible rows only.
            random.Random(self.seed).shuffle(ranked)
        else:
            ranked.sort(key=lambda item: -item[1][self.ranking_feature])
        selected = [row for row, _features in ranked[:self.count]]
        return self.make_context(target_record, selected, source_table, schema, reason)

    def make_context(self, target: Row, selected: list[Row], source: list[Row],
                    schema: CompetitionSchema, reason: str | None = None) -> CompetitionContext:
        rows = [target, *selected]
        indices = [source.index(row) for row in rows]
        row_ids = ["row_" + hashlib.sha256(json.dumps(
            [index, row], ensure_ascii=False, sort_keys=True, allow_nan=False
        ).encode()).hexdigest()[:24] for index, row in zip(indices, rows)]
        per_candidate = [pair_features(target, row, schema) for row in selected]
        features = {
            name: sum(item[name] for item in per_candidate) / len(per_candidate) if per_candidate else None
            for name in ("field_overlap", "value_similarity", "entity_similarity", "row_similarity")
        }
        metadata = {
            "competition_pattern": self.competition_pattern,
            "competition_type": self.competition_pattern,  # compatibility alias, not an error type
            "context_purpose": "input_difficulty",
            "candidate_count": len(rows),
            "target_row_id": row_ids[0], "candidate_row_ids": row_ids,
            "source_row_indices": indices, "difficulty_level": self.difficulty_level,
            "sampling_seed": self.seed, **features,
            "candidate_features": per_candidate,
            "structured_schema": asdict(schema),
        }
        features["candidate_count"] = len(rows)
        return CompetitionContext(self.competition_pattern, deepcopy(target), deepcopy(selected),
                                 features, metadata, "ready" if selected else "skipped",
                                 None if selected else reason or "NO_COMPATIBLE_DISTRACTOR_ROW")

    @property
    def competition_type(self):
        """Deprecated name for input competition pattern."""
        return self.competition_pattern

    def generate_candidates(self, target_record, source_table, schema):
        """Compatibility entry; returns CompetitionContext, never wrong outputs."""
        return self.generate_context(target_record, source_table, schema)

    def make_sample(self, target, selected, source, schema, reason=None):
        return self.make_context(target, selected, source, schema, reason)

    @staticmethod
    def different_entity(target, candidate, schema):
        return any(target[k] != candidate[k] for k in schema.entity_fields)

    @staticmethod
    def different_value(target, candidate, schema):
        return any(target[k] != candidate[k] for k in schema.target_fields)
