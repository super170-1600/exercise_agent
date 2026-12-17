from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from reverseie.core import CanonicalSample
from reverseie.augmentation.operators import CandidateGenerator, ComplexityOperator
from reverseie.augmentation.operators.prompts import DIFFICULTY_STRATEGIES, build_extraction_aware_prompt


def sample(): return CanonicalSample("x","ondemand","John works at Microsoft.","Extract",{"rows":[{"company":"Microsoft"}]},metadata={"language":"en"})


class LLM:
    def __init__(self,rows):self.rows=rows
    def complete(self,s,u):return SimpleNamespace(content=json.dumps({"candidates":self.rows}),request_id="r",model="fake")


def row(strategies): return {"text":"John works at Microsoft.","applied_structural_operator":"information_reorder","selected_difficulty_strategies":strategies,"difficulty_rationale":"Uses existing facts only.","gold_uniquely_recoverable":True}


def test_prompt_contains_five_strategy_library_and_anti_examples():
    system,user=build_extraction_aware_prompt(sample(),ComplexityOperator.INFORMATION_REORDER,["Microsoft"],3);payload=json.loads(user)
    assert set(payload["difficulty_strategy_library"])==set(DIFFICULTY_STRATEGIES) and len(DIFFICULTY_STRATEGIES)==5
    assert "Structural complexity alone is NOT sufficient" in system and "while A" in system


def test_generator_keeps_self_reported_audit_in_metadata():
    candidates=CandidateGenerator(LLM([row(["cue_obscurity"])]*3),3).generate_extraction_aware(sample(),ComplexityOperator.INFORMATION_REORDER)
    assert len(candidates)==3 and candidates[0].generation_metadata["selected_difficulty_strategies"]==["cue_obscurity"]
    assert candidates[0].generation_metadata["audit_is_self_reported"] is True


def test_generator_rejects_unknown_or_more_than_two_strategies():
    with pytest.raises(RuntimeError,match="EXTRACTION_AWARE_INVALID_RESPONSE"):
        CandidateGenerator(LLM([row(["unknown"])]*3),3).generate_extraction_aware(sample(),ComplexityOperator.INFORMATION_REORDER)
    with pytest.raises(RuntimeError,match="EXTRACTION_AWARE_INVALID_RESPONSE"):
        CandidateGenerator(LLM([row(["cue_obscurity","relation_binding","evidence_dispersion"])]*3),3).generate_extraction_aware(sample(),ComplexityOperator.INFORMATION_REORDER)
