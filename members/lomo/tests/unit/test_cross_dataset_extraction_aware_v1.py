from __future__ import annotations

import json
from types import SimpleNamespace

from reverseie.core import CanonicalSample
from reverseie.augmentation.operators import CandidateGenerator, ComplexityOperator, extract_numeric_literals, validate_facts
from reverseie.augmentation.operators.placeholders import placeholderize_record
from reverseie.augmentation.operators.prompts import build_extraction_aware_prompt


def _sample():
    return CanonicalSample("p", "ondemand", "review_date 2026-01-15; attendance_rate 66", "extract", {"review_date": "2026-01-15", "attendance_rate": 66}, metadata={"language": "en"})


def _row(text):
    return {"text": text, "applied_structural_operator": "information_reorder", "selected_difficulty_strategies": ["cue_obscurity"], "difficulty_rationale": "existing facts", "gold_uniquely_recoverable": True}


class SequencedLLM:
    def __init__(self, payloads): self.payloads, self.calls = list(payloads), 0
    def complete(self, system, user):
        value = self.payloads[self.calls]; self.calls += 1
        return SimpleNamespace(content=json.dumps(value), request_id=f"r{self.calls}", model="fake")


def test_cjk_adjacent_numeric_literals_and_introduced_number():
    source = "数量4，出勤率66%，温度38.2°C，金额43251.76 GBP，日期2026年1月15日"
    assert {"4", "66", "38.2", "43251.76", "2026", "1", "15"} <= extract_numeric_literals(source)
    assert validate_facts(source, source, ["4", "66", "38.2"])["passed"]
    assert validate_facts(source, source + "，新增39", ["4"])["reject_reasons"] == ["INTRODUCED_NUMERIC_LITERAL"]


def test_native_placeholder_integration_restores_exact_gold_and_spans():
    protected, mapping = placeholderize_record([{"review_date": "2026-01-15", "attendance_rate": 66}])
    text = "Attendance was [[R0_F1]]%, on [[R0_F0]]."
    llm = SequencedLLM([{"candidates": [_row(text), _row(text.replace("Attendance", "Recorded attendance"))]}])
    candidates = CandidateGenerator(llm, 2).generate_extraction_aware_with_placeholders(_sample(), protected, mapping, ComplexityOperator.INFORMATION_REORDER)
    assert all(c.generation_metadata["placeholder_valid"] and c.generation_metadata["restore_valid"] for c in candidates)
    assert all("2026-01-15" in c.text and c.generation_metadata["gold_span_count"] == 2 for c in candidates)


def test_exact_k_schema_gets_one_retry_only():
    good = {"candidates": [_row("A 2026-01-15 66"), _row("B 2026-01-15 66")]}
    llm = SequencedLLM([{"candidates": [_row("only one")]}, good])
    result = CandidateGenerator(llm, 2).generate_extraction_aware(_sample(), ComplexityOperator.INFORMATION_REORDER, max_schema_retries=1)
    assert len(result) == 2 and llm.calls == 2 and result[0].generation_metadata["schema_retry_used"]


def test_prompt_has_strategy_applicability_guards_and_exact_k_contract():
    _, user = build_extraction_aware_prompt(_sample(), ComplexityOperator.INFORMATION_REORDER, ["2026-01-15", "66"], 2)
    payload = json.loads(user); rules = " ".join(payload["strategy_rules"])
    assert "Do NOT choose candidate_competition" in rules and "Do NOT choose relation_binding" in rules and "Do NOT choose state_temporal_resolution" in rules
    assert payload["num_candidates"] == 2
    assert payload["output_contract"]["required_candidate_count"] == 2
    assert len(payload["output_contract"]["candidates"]) == 2
