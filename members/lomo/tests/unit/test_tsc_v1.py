from __future__ import annotations

from pathlib import Path

import pytest

from reverseie.core import CanonicalSample
from reverseie.complexity import DependencyParserUnavailable, DependencyToken, ParsedDocument, SpacyDependencyParser, TSCScorer, bucket_samples, extract_target_values, match_target


class FixedParser:
    def __init__(self, documents):
        self.documents = documents

    def parse(self, text):
        return self.documents[text]


def document(text, specs):
    tokens, cursor = [], 0
    for index, (word, head, dependency, sentence) in enumerate(specs):
        start = text.index(word, cursor)
        tokens.append(DependencyToken(index, word, start, start + len(word), head, dependency, sentence))
        cursor = start + len(word)
    return ParsedDocument(text, tuple(tokens))


CONFIG = {
    "version": "tsc_v1", "dependency_radius": 2, "depth_cap": 5, "distance_cap": 8, "clause_cap": 3,
    "weights": {"dependency_entropy": 0.25, "dependency_depth": 0.25, "target_distance": 0.25, "clause_complexity": 0.25},
}


def sample(text, target):
    return CanonicalSample("x", "ondemand", text, "Extract values.", target)


def test_target_extraction_and_matching_contract():
    table = "| Product | Price |\n| --- | --- |\n| Camera | $20 |\n| N/A | - |"
    assert extract_target_values(table) == ["Camera", "$20"]
    text = "New   York and new York; NEW YORK."
    match = match_target(text, " New York ")
    assert match.matched and match.start == 0 and match.occurrence_count == 3
    assert match_target("Microsoft", "microsoft").matched
    assert not match_target("The U.S.", "United States").matched


def test_complex_sentence_scores_above_simple_sentence():
    simple = "John works at Microsoft."
    complex_text = "Microsoft, which John joined after leaving a startup, employs him."
    simple_doc = document(simple, [("John", 1, "nsubj", 0), ("works", 1, "ROOT", 0), ("at", 1, "prep", 0), ("Microsoft", 2, "pobj", 0), (".", 1, "punct", 0)])
    complex_doc = document(complex_text, [("Microsoft", 7, "nsubj", 0), ("which", 3, "obj", 0), ("John", 3, "nsubj", 0), ("joined", 0, "acl:relcl", 0), ("after", 3, "prep", 0), ("leaving", 4, "advcl", 0), ("startup", 5, "obj", 0), ("employs", 7, "ROOT", 0), ("him", 7, "obj", 0), (".", 7, "punct", 0)])
    scorer = TSCScorer(FixedParser({simple: simple_doc, complex_text: complex_doc}), CONFIG)
    assert scorer.score(sample(complex_text, {"rows": [{"company": "Microsoft"}]})).metadata["syntactic_complexity"]["score_mean"] > scorer.score(sample(simple, {"rows": [{"company": "Microsoft"}]})).metadata["syntactic_complexity"]["score_mean"]


def test_unavailable_when_gold_is_absent():
    text = "John works here."
    parsed = document(text, [("John", 1, "nsubj", 0), ("works", 1, "ROOT", 0), ("here", 1, "advmod", 0), (".", 1, "punct", 0)])
    result = TSCScorer(FixedParser({text: parsed}), CONFIG).score(sample(text, {"rows": [{"company": "Microsoft"}]}))
    complexity = result.metadata["syntactic_complexity"]
    assert complexity["score_mean"] is None and complexity["score_max"] is None and complexity["level"] == "unavailable"


def test_quantile_bucketing_is_stable():
    samples = []
    for index in range(1, 10):
        metadata = {"syntactic_complexity": {"score_mean": index / 10, "level": "pending"}}
        samples.append(CanonicalSample(str(index), "ondemand", "x", "x", "x", metadata=metadata))
    first, thresholds = bucket_samples(samples)
    second, thresholds_again = bucket_samples(samples)
    assert thresholds == thresholds_again == {"q33": 0.364, "q66": 0.628, "low_quantile": 0.33, "high_quantile": 0.66}
    assert [x.metadata["syntactic_complexity"]["level"] for x in first] == [x.metadata["syntactic_complexity"]["level"] for x in second]
