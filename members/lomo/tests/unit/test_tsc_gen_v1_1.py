from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from reverseie.core import CanonicalSample
from reverseie.complexity import DependencyToken, ParsedDocument, TSCScorer
from reverseie.augmentation.operators import CandidateGenerator, ComplexityOperator, GeneratedCandidate, OPERATOR_REGISTRY, analyze_patterns, select_candidate, validate_facts


class FakeLLM:
    def __init__(self, texts): self.texts = texts
    def complete(self, system, user): return SimpleNamespace(content=json.dumps({"candidates": self.texts}), request_id="r1", model="fake")


class EchoLLM:
    def __init__(self): self.calls = 0
    def complete(self, system, user):
        self.calls += 1; text = json.loads(user)["original_text"]
        return SimpleNamespace(content=json.dumps({"candidates": [text, text, text]}), request_id=f"r{self.calls}", model="echo")


class FlatParser:
    def parse(self, text):
        words, tokens, cursor = text.split(), [], 0
        root = 0
        for index, word in enumerate(words):
            start = text.index(word, cursor); clean = word.rstrip(".,")
            tokens.append(DependencyToken(index, clean, start, start + len(clean), root, "ROOT" if index == root else "dep", 0)); cursor = start + len(word)
        return ParsedDocument(text, tuple(tokens))


CONFIG = {"version":"tsc_v1","dependency_radius":2,"depth_cap":5,"distance_cap":8,"clause_cap":3,"weights":{"dependency_entropy":.25,"dependency_depth":.25,"target_distance":.25,"clause_complexity":.25}}


def test_operator_registry_has_exactly_four_v1_1_operators():
    assert set(OPERATOR_REGISTRY) == {"target_distance", "cross_clause", "information_reorder", "nested_clause"}


def test_repeated_while_is_rejected_but_single_while_passes():
    target = {"rows": [{"company": "Microsoft"}]}
    assert not analyze_patterns("Microsoft while A, while B, while C.", target)["passed"]
    assert analyze_patterns("Microsoft grew while John worked.", target)["passed"]


def test_repeated_direct_field_value_template_is_detected():
    target = {"rows": [{"name": "A", "account": "B", "status": "C"}]}
    result = analyze_patterns("name was A, account was B, status was C.", target)
    assert result["direct_cue_rate"] == 1 and not result["passed"]


def test_missing_fact_value_is_rejected():
    result = validate_facts("John works at Microsoft in 2025.", "John works there in 2025.", ["John", "Microsoft", "2025"])
    assert not result["passed"] and result["missing_values"] == ["Microsoft"]


def test_candidate_generator_contract_and_existing_tsc_scorer_reuse():
    text = "John works at Microsoft."
    sample = CanonicalSample("x", "ondemand", text, "Extract.", {"rows": [{"person": "John", "company": "Microsoft"}]})
    candidates = CandidateGenerator(FakeLLM([text, text, text]), 3).generate(sample, ComplexityOperator.INFORMATION_REORDER)
    assert len(candidates) == 3 and all(item.operator == "information_reorder" for item in candidates)
    scored = TSCScorer(FlatParser(), CONFIG).score(sample)
    assert scored.metadata["syntactic_complexity"]["score_mean"] is not None


def test_selector_reuses_q33_q66_and_high_direct_cue_gate():
    passing = GeneratedCandidate("a", "nested_clause", "x", fact_valid=True, pattern_filter={"passed": True, "direct_cue_rate": 0.2}, tsc={"score_mean": 0.8})
    direct = GeneratedCandidate("b", "nested_clause", "x", fact_valid=True, pattern_filter={"passed": True, "direct_cue_rate": 0.8}, tsc={"score_mean": 0.9})
    assert select_candidate([passing, direct], "high", 0.3, 0.6, 0.5) is passing
