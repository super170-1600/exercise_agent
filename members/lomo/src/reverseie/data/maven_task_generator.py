"""Independent deterministic TaskPair generation for MAVEN event mentions."""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass

from reverseie.core import TaskPair
from reverseie.data.maven_adapter import EventSourceItem


_TYPE_WORD = re.compile(r"[A-Za-z0-9]+")


def _stable_id(prefix: str, *values: object) -> str:
    payload = json.dumps(values, ensure_ascii=False, sort_keys=True)
    return prefix + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _features(value: str) -> set[str]:
    normalized = " ".join(_TYPE_WORD.findall(value.replace("_", " ").casefold()))
    compact = normalized.replace(" ", "")
    features = set(normalized.split())
    features.update(compact[index : index + 3] for index in range(max(0, len(compact) - 2)))
    return features


def event_type_similarity(left: "EventTypeCandidate", right: "EventTypeCandidate") -> float:
    left_features = _features(left.event_type)
    right_features = _features(right.event_type)
    union = left_features | right_features
    return len(left_features & right_features) / len(union) if union else 0.0


@dataclass(frozen=True)
class EventTypeCandidate:
    event_type: str
    event_type_id: int | str | None


class EventCandidateSampler:
    """Select random controls or name-similar hard negative event types."""

    def __init__(self, sources: list[EventSourceItem], seed: int = 42):
        catalog: dict[str, EventTypeCandidate] = {}
        for source in sources:
            candidate = EventTypeCandidate(source.event_type, source.event_type_id)
            previous = catalog.setdefault(source.event_type, candidate)
            if previous != candidate:
                raise ValueError(f"MAVEN_EVENT_TYPE_ID_CONFLICT:{source.event_type}")
        if len(catalog) < 2:
            raise ValueError("MAVEN_CANDIDATE_EVENT_TYPES_INSUFFICIENT")
        self.catalog = catalog
        self._rng = random.Random(seed)

    def select(
        self, positive_event_type: str, difficulty: str
    ) -> tuple[EventTypeCandidate, float]:
        if positive_event_type not in self.catalog:
            raise ValueError(f"MAVEN_POSITIVE_EVENT_TYPE_UNKNOWN:{positive_event_type}")
        if difficulty not in {"control", "hard"}:
            raise ValueError(f"MAVEN_CANDIDATE_DIFFICULTY_INVALID:{difficulty}")
        positive = self.catalog[positive_event_type]
        negatives = [candidate for name, candidate in sorted(self.catalog.items())
                     if name != positive_event_type]
        if difficulty == "control":
            selected = self._rng.choice(negatives)
        else:
            selected = min(
                negatives,
                key=lambda candidate: (
                    -event_type_similarity(positive, candidate),
                    candidate.event_type,
                ),
            )
        return selected, event_type_similarity(positive, selected)


def _answer(source: EventSourceItem) -> dict:
    return {
        "event_type": {
            "name": source.event_type,
            "type_id": source.event_type_id,
        },
        "trigger": {
            "text": source.trigger,
            "sentence_index": source.sentence_index,
            "token_span": source.trigger_span,
        },
        "arguments": source.arguments,
    }


def _lineage(source: EventSourceItem) -> list[dict]:
    common = {
        "record_key": source.source_id,
        "evidence": source.sentence_text,
        "document_id": source.document_id,
        "event_id": source.event_id,
        "mention_id": source.mention_id,
    }
    return [
        {
            **common,
            "canonical_field": "event_type",
            "source_value": {
                "name": source.event_type,
                "type_id": source.event_type_id,
            },
        },
        {
            **common,
            "canonical_field": "trigger",
            "source_value": {
                "text": source.trigger,
                "sentence_index": source.sentence_index,
                "token_span": source.trigger_span,
            },
        },
        {
            **common,
            "canonical_field": "arguments",
            "source_value": source.arguments,
        },
    ]


def _candidate_provenance(
    candidate: EventTypeCandidate, difficulty: str, similarity: float
) -> dict:
    return {
        "event_type": candidate.event_type,
        "event_type_id": candidate.event_type_id,
        "source": "MAVEN event type catalog",
        "selection": difficulty,
        "type_name_similarity": similarity,
    }


class MavenTaskGenerator:
    """PoC generator isolated from the existing Base/Fusion generators."""

    def __init__(self, sources: list[EventSourceItem], seed: int = 42):
        if len(sources) < 10:
            raise ValueError("MAVEN_SOURCE_POOL_TOO_SMALL")
        self.sources = list(sources)
        self._rng = random.Random(seed)
        self.sampler = EventCandidateSampler(sources, seed)
        self._by_type: dict[str, list[EventSourceItem]] = {}
        for source in sources:
            self._by_type.setdefault(source.event_type, []).append(source)

    def _take(self, count: int) -> list[EventSourceItem]:
        if count > len(self.sources):
            raise ValueError("MAVEN_SAMPLE_COUNT_EXCEEDS_POOL")
        return self._rng.sample(self.sources, count)

    def _pair(
        self,
        kind: str,
        sources: list[EventSourceItem],
        instruction: str,
        canonical_text: str,
        gold_answer: object,
        metadata: dict | None = None,
    ) -> TaskPair:
        source_ids = [source.source_id for source in sources]
        task_id = _stable_id("maven_tv_", kind, source_ids, instruction)
        group_id = _stable_id("maven_grp_", [source.document_id for source in sources])
        source_id = _stable_id("maven_src_", kind, source_ids)
        provenance = {
            "original_sample_ids": source_ids,
            "document_ids": [source.document_id for source in sources],
            "event_ids": [source.event_id for source in sources],
            "mention_ids": [source.mention_id for source in sources],
            "positive_event_types": [source.event_type for source in sources],
            **(metadata or {}),
        }
        return TaskPair(
            task_view_id=task_id,
            group_id=group_id,
            source_id=source_id,
            domain="maven_event",
            language="en",
            instruction_language="en",
            canonical_text=canonical_text,
            header_type="event_header",
            selected_canonical_fields=["event_type", "trigger", "arguments"],
            surface_schema={
                "event_type": "event_type",
                "trigger": "trigger",
                "arguments": "arguments",
            },
            instruction=instruction,
            serializer="json",
            gold_answer=gold_answer,
            gold_lineage=[entry for source in sources for entry in _lineage(source)],
            audit_metadata={
                "schema_type": "event",
                "task_kind": kind,
                "maven_provenance": provenance,
            },
        )

    def generate_base(self, count: int) -> list[TaskPair]:
        return [
            self._pair(
                "base",
                [source],
                f"Extract the event triggered by {source.trigger!r} in the sentence.",
                source.sentence_text,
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
                f"Evidence {position}: {source.sentence_text}"
                for position, source in enumerate(sources, 1)
            )
            triggers = [source.trigger for source in sources]
            output.append(
                self._pair(
                    "multitarget",
                    sources,
                    "Extract the events triggered by "
                    + json.dumps(triggers, ensure_ascii=False)
                    + " from their labeled evidence passages.",
                    text,
                    [_answer(source) for source in sources],
                    {"target_count": 2},
                )
            )
        return output

    def generate_competition(self, count: int) -> list[TaskPair]:
        output = []
        for index, source in enumerate(self._take(count)):
            difficulty = "control" if index % 2 == 0 else "hard"
            candidate, similarity = self.sampler.select(source.event_type, difficulty)
            distractor = self._rng.choice(self._by_type[candidate.event_type])
            choices = [source.event_type, candidate.event_type]
            self._rng.shuffle(choices)
            output.append(
                self._pair(
                    "competition",
                    [source],
                    f"For trigger {source.trigger!r} in Target evidence, select its event type from "
                    + json.dumps(choices, ensure_ascii=False)
                    + ". Ignore the Competing evidence when producing Gold.",
                    f"Target evidence: {source.sentence_text}\n"
                    f"Competing evidence: {distractor.sentence_text}",
                    _answer(source),
                    {
                        "difficulty": difficulty,
                        "candidate_event_type": _candidate_provenance(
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
            candidate, similarity = self.sampler.select(source.event_type, difficulty)
            choices = [source.event_type, candidate.event_type]
            self._rng.shuffle(choices)
            output.append(
                self._pair(
                    "A",
                    [source],
                    f"Choose the event type expressed by trigger {source.trigger!r} from "
                    + json.dumps(choices, ensure_ascii=False) + ".",
                    source.sentence_text,
                    _answer(source),
                    {
                        "difficulty": difficulty,
                        "candidate_event_type": _candidate_provenance(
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
    "EventCandidateSampler",
    "EventTypeCandidate",
    "MavenTaskGenerator",
    "event_type_similarity",
]
