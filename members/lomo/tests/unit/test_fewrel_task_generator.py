from __future__ import annotations

from collections import Counter
from pathlib import Path

from reverseie.data.fewrel_adapter import load_fewrel_sources
from reverseie.data.fewrel_task_generator import (
    FewRelCandidateSampler,
    FewRelTaskGenerator,
    relation_similarity,
)


DATA_PATH = Path(
    "data/source/external_ie/raw/re/fewrel_official/data/train_wiki.json"
)


def test_poc_counts_direction_and_provenance():
    sources = load_fewrel_sources(DATA_PATH)
    by_id = {source.source_id: source for source in sources}
    pairs = FewRelTaskGenerator(sources, seed=42).generate_poc()

    assert Counter(pair.audit_metadata["task_kind"] for pair in pairs) == {
        "base": 10,
        "multitarget": 5,
        "competition": 5,
        "A": 5,
    }
    for pair in pairs:
        provenance = pair.audit_metadata["fewrel_provenance"]
        assert provenance["original_sample_ids"]
        assert provenance["positive_relations"]
        answers = pair.gold_answer if isinstance(pair.gold_answer, list) else [pair.gold_answer]
        assert len(answers) == len(provenance["original_sample_ids"])
        for source_id, answer in zip(provenance["original_sample_ids"], answers):
            source = by_id[source_id]
            assert answer["head"]["entity_id"] == source.head.entity_id
            assert answer["relation"]["relation_id"] == source.relation_id
            assert answer["tail"]["entity_id"] == source.tail.entity_id
        if pair.audit_metadata["task_kind"] in {"competition", "A"}:
            candidate = provenance["candidate_relation"]
            assert provenance["difficulty"] in {"control", "hard"}
            assert candidate["selection"] == provenance["difficulty"]
            assert candidate["relation_id"] not in provenance["positive_relations"]
            assert candidate["source"] == "FewRel relation catalog (pid2name.json)"


def test_hard_candidate_maximizes_catalog_similarity():
    sources = load_fewrel_sources(DATA_PATH)
    sampler = FewRelCandidateSampler(sources, seed=42)
    positive_id = sources[0].relation_id
    selected, score = sampler.select(positive_id, "hard")
    positive = sampler.catalog[positive_id]
    possible = [
        relation_similarity(positive, candidate)
        for relation_id, candidate in sampler.catalog.items()
        if relation_id != positive_id
    ]

    assert selected.relation_id != positive_id
    assert score == max(possible)
