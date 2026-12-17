from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from reverseie.data.maven_adapter import sample_maven_sources
from reverseie.data.maven_task_generator import (
    EventCandidateSampler,
    MavenTaskGenerator,
    event_type_similarity,
)


DATA_PATH = Path("data/source/external_ie/raw/event/train.jsonl")


def _sources():
    return sample_maven_sources(DATA_PATH, count=500, seed=42)


def test_poc_counts_lineage_trigger_candidate_isolation_and_canonical_fields():
    sources = _sources()
    by_id = {source.source_id: source for source in sources}
    pairs = MavenTaskGenerator(sources, seed=42).generate_poc()
    required = {
        "instruction", "canonical_text", "gold_answer", "gold_lineage",
        "group_id", "source_id", "task_view_id",
    }

    assert Counter(pair.audit_metadata["task_kind"] for pair in pairs) == {
        "base": 10, "multitarget": 5, "competition": 5, "A": 5,
    }
    assert all(required <= pair.to_dict().keys() for pair in pairs)
    assert len({pair.source_id for pair in pairs}) == len(pairs)
    for pair in pairs:
        provenance = pair.audit_metadata["maven_provenance"]
        answers = pair.gold_answer if isinstance(pair.gold_answer, list) else [pair.gold_answer]
        for source_id, answer in zip(provenance["original_sample_ids"], answers):
            source = by_id[source_id]
            assert answer["event_type"]["name"] == source.event_type
            assert answer["trigger"]["text"] == source.trigger
            assert answer["trigger"]["token_span"] == source.trigger_span
            matching = [row for row in pair.gold_lineage
                        if row["record_key"] == source_id]
            assert {row["event_id"] for row in matching} == {source.event_id}
            assert {row["mention_id"] for row in matching} == {source.mention_id}
        if pair.audit_metadata["task_kind"] in {"competition", "A"}:
            candidate = provenance["candidate_event_type"]
            assert candidate["event_type"] not in provenance["positive_event_types"]
            assert candidate["selection"] == provenance["difficulty"]
            serialized_gold = json.dumps(
                {"gold": pair.gold_answer, "lineage": pair.gold_lineage},
                ensure_ascii=False,
            )
            assert candidate["event_type"] not in serialized_gold


def test_hard_candidate_maximizes_type_name_similarity_and_ids_are_stable():
    sources = _sources()
    sampler = EventCandidateSampler(sources, seed=42)
    positive_type = sources[0].event_type
    selected, score = sampler.select(positive_type, "hard")
    positive = sampler.catalog[positive_type]
    possible = [event_type_similarity(positive, candidate)
                for name, candidate in sampler.catalog.items()
                if name != positive_type]

    assert selected.event_type != positive_type
    assert score == max(possible)
    first = MavenTaskGenerator(sources, seed=42).generate_poc()
    second = MavenTaskGenerator(sources, seed=42).generate_poc()
    assert [pair.source_id for pair in first] == [pair.source_id for pair in second]
    assert [pair.task_view_id for pair in first] == [pair.task_view_id for pair in second]
