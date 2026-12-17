"""Independent deterministic TaskPair generation for FewRel relation data."""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from typing import Iterable

from reverseie.core import TaskPair
from reverseie.data.fewrel_adapter import RelationEntity, RelationSourceItem


_WORD = re.compile(r"[a-z0-9]+")


def _stable_id(prefix: str, *values: object) -> str:
    payload = json.dumps(values, ensure_ascii=False, sort_keys=True)
    return prefix + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _terms(name: str, description: str) -> set[str]:
    return set(_WORD.findall(f"{name} {description}".casefold()))


def relation_similarity(left: "RelationCandidate", right: "RelationCandidate") -> float:
    left_terms = _terms(left.relation_name, left.relation_description)
    right_terms = _terms(right.relation_name, right.relation_description)
    union = left_terms | right_terms
    return len(left_terms & right_terms) / len(union) if union else 0.0


@dataclass(frozen=True)
class RelationCandidate:
    relation_id: str
    relation_name: str
    relation_description: str


class FewRelCandidateSampler:
    """Select random controls or lexically similar hard negative relations."""

    def __init__(self, sources: Iterable[RelationSourceItem], seed: int = 42):
        catalog: dict[str, RelationCandidate] = {}
        for source in sources:
            candidate = RelationCandidate(
                source.relation_id,
                source.relation_name,
                source.relation_description,
            )
            previous = catalog.setdefault(source.relation_id, candidate)
            if previous != candidate:
                raise ValueError(f"FEWREL_RELATION_METADATA_CONFLICT:{source.relation_id}")
        if len(catalog) < 2:
            raise ValueError("FEWREL_CANDIDATE_RELATIONS_INSUFFICIENT")
        self.catalog = catalog
        self._rng = random.Random(seed)

    def select(
        self, positive_relation_id: str, difficulty: str
    ) -> tuple[RelationCandidate, float]:
        if positive_relation_id not in self.catalog:
            raise ValueError(f"FEWREL_POSITIVE_RELATION_UNKNOWN:{positive_relation_id}")
        if difficulty not in {"control", "hard"}:
            raise ValueError(f"FEWREL_CANDIDATE_DIFFICULTY_INVALID:{difficulty}")
        positive = self.catalog[positive_relation_id]
        negatives = [
            candidate
            for relation_id, candidate in sorted(self.catalog.items())
            if relation_id != positive_relation_id
        ]
        if difficulty == "control":
            selected = self._rng.choice(negatives)
        else:
            selected = min(
                negatives,
                key=lambda candidate: (
                    -relation_similarity(positive, candidate),
                    candidate.relation_id,
                ),
            )
        return selected, relation_similarity(positive, selected)


def _entity(entity: RelationEntity) -> dict:
    return {
        "surface": entity.surface,
        "entity_id": entity.entity_id,
        "mention_spans": entity.mention_spans,
    }


def _answer(source: RelationSourceItem) -> dict:
    return {
        "head": _entity(source.head),
        "relation": {
            "relation_id": source.relation_id,
            "relation_name": source.relation_name,
        },
        "tail": _entity(source.tail),
    }


def _lineage(source: RelationSourceItem) -> list[dict]:
    return [
        {
            "record_key": source.source_id,
            "canonical_field": "head_entity",
            "source_value": _entity(source.head),
            "evidence": source.text,
        },
        {
            "record_key": source.source_id,
            "canonical_field": "relation",
            "source_value": {
                "relation_id": source.relation_id,
                "relation_name": source.relation_name,
            },
            "evidence": source.text,
        },
        {
            "record_key": source.source_id,
            "canonical_field": "tail_entity",
            "source_value": _entity(source.tail),
            "evidence": source.text,
        },
    ]


def _candidate_provenance(
    candidate: RelationCandidate, difficulty: str, similarity: float
) -> dict:
    return {
        "relation_id": candidate.relation_id,
        "relation_name": candidate.relation_name,
        "relation_description": candidate.relation_description,
        "source": "FewRel relation catalog (pid2name.json)",
        "selection": difficulty,
        "semantic_similarity": similarity,
    }


class FewRelTaskGenerator:
    """PoC generator that does not depend on the flat Base/Fusion generators."""

    def __init__(self, sources: list[RelationSourceItem], seed: int = 42):
        if len(sources) < 10:
            raise ValueError("FEWREL_SOURCE_POOL_TOO_SMALL")
        self.sources = list(sources)
        self.seed = seed
        self._rng = random.Random(seed)
        self.sampler = FewRelCandidateSampler(sources, seed)
        self._by_relation: dict[str, list[RelationSourceItem]] = {}
        for source in sources:
            self._by_relation.setdefault(source.relation_id, []).append(source)

    def _take(self, count: int) -> list[RelationSourceItem]:
        if count > len(self.sources):
            raise ValueError("FEWREL_SAMPLE_COUNT_EXCEEDS_POOL")
        return self._rng.sample(self.sources, count)

    def _pair(
        self,
        kind: str,
        sources: list[RelationSourceItem],
        instruction: str,
        canonical_text: str,
        gold_answer: object,
        metadata: dict | None = None,
    ) -> TaskPair:
        source_ids = [source.source_id for source in sources]
        task_id = _stable_id("fewrel_tv_", kind, source_ids, instruction)
        group_id = _stable_id("fewrel_grp_", source_ids)
        combined_source_id = _stable_id("fewrel_src_", source_ids)
        audit = {
            "schema_type": "entity_relation",
            "task_kind": kind,
            "fewrel_provenance": {
                "original_sample_ids": source_ids,
                "positive_relations": [source.relation_id for source in sources],
                **(metadata or {}),
            },
        }
        lineage = [entry for source in sources for entry in _lineage(source)]
        return TaskPair(
            task_view_id=task_id,
            group_id=group_id,
            source_id=combined_source_id,
            domain="fewrel_relation",
            language="en",
            instruction_language="en",
            canonical_text=canonical_text,
            header_type="relation_header",
            selected_canonical_fields=["head_entity", "relation", "tail_entity"],
            surface_schema={
                "head_entity": "head",
                "relation": "relation",
                "tail_entity": "tail",
            },
            instruction=instruction,
            serializer="json",
            gold_answer=gold_answer,
            gold_lineage=lineage,
            audit_metadata=audit,
        )

    def generate_base(self, count: int) -> list[TaskPair]:
        return [
            self._pair(
                "base",
                [source],
                "Extract the directed head-relation-tail fact expressed in the text.",
                source.text,
                _answer(source),
            )
            for source in self._take(count)
        ]

    def generate_multitarget(self, count: int) -> list[TaskPair]:
        selected = self._take(count * 2)
        output = []
        for index in range(count):
            sources = selected[index * 2 : index * 2 + 2]
            text = "\n".join(
                f"Evidence {position}: {source.text}"
                for position, source in enumerate(sources, 1)
            )
            output.append(
                self._pair(
                    "multitarget",
                    sources,
                    "Extract every directed head-relation-tail fact from the evidence passages.",
                    text,
                    [_answer(source) for source in sources],
                    {"target_count": len(sources)},
                )
            )
        return output

    def generate_competition(self, count: int) -> list[TaskPair]:
        output = []
        for index, source in enumerate(self._take(count)):
            difficulty = "control" if index % 2 == 0 else "hard"
            candidate, similarity = self.sampler.select(source.relation_id, difficulty)
            distractor = self._rng.choice(self._by_relation[candidate.relation_id])
            choices = [
                {"relation_id": source.relation_id, "relation_name": source.relation_name},
                {"relation_id": candidate.relation_id, "relation_name": candidate.relation_name},
            ]
            self._rng.shuffle(choices)
            text = f"Target evidence: {source.text}\nCompeting evidence: {distractor.text}"
            output.append(
                self._pair(
                    "competition",
                    [source],
                    "Using only the Target evidence, select its relation from these candidates: "
                    + json.dumps(choices, ensure_ascii=False),
                    text,
                    _answer(source),
                    {
                        "difficulty": difficulty,
                        "candidate_relation": _candidate_provenance(
                            candidate, difficulty, similarity
                        ),
                        "candidate_source_sample_id": distractor.source_id,
                    },
                )
            )
        return output

    def generate_ambiguity(self, count: int) -> list[TaskPair]:
        output = []
        for index, source in enumerate(self._take(count)):
            difficulty = "hard" if index % 2 == 0 else "control"
            candidate, similarity = self.sampler.select(source.relation_id, difficulty)
            choices = [
                {"relation_id": source.relation_id, "relation_name": source.relation_name},
                {"relation_id": candidate.relation_id, "relation_name": candidate.relation_name},
            ]
            self._rng.shuffle(choices)
            output.append(
                self._pair(
                    "A",
                    [source],
                    "Choose the relation expressed between the marked head and tail entities from: "
                    + json.dumps(choices, ensure_ascii=False),
                    source.text,
                    _answer(source),
                    {
                        "difficulty": difficulty,
                        "candidate_relation": _candidate_provenance(
                            candidate, difficulty, similarity
                        ),
                    },
                )
            )
        return output

    def generate_poc(self) -> list[TaskPair]:
        return [
            *self.generate_base(10),
            *self.generate_multitarget(5),
            *self.generate_competition(5),
            *self.generate_ambiguity(5),
        ]


__all__ = [
    "FewRelCandidateSampler",
    "FewRelTaskGenerator",
    "RelationCandidate",
    "relation_similarity",
]
