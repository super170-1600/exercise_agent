from __future__ import annotations

from copy import deepcopy

import yaml
from pathlib import Path

from reverseie.augmentation.competition_generation.implementation import CompetitionCandidate
from reverseie.augmentation.extreme.generator import ExtremeBranch
from reverseie.augmentation.extreme.models import ExtremeCandidate, ExtremeEvidence
from reverseie.augmentation.extreme.recipes import ExtremeRecipe, RecipeSpec
from reverseie.augmentation.extreme.validators import ExtremeCapabilityValidator
from reverseie.augmentation.extreme.runner import _public_sources
from reverseie.core import SourceItem
from reverseie.generation.robust_generator import TextGenerator


CONFIG = {
    "thresholds": {"min_target_fields": 2, "min_evidence_sentences": 3, "min_sentence_distance": 2, "min_records": 2, "min_distractors": 1, "composite_min_factors": 3},
    "structural_weights": {"open_schema": .2, "cross_sentence": .15, "long_distance": .15, "multi_record": .15, "distractor": .1, "competition": .1, "dispersion": .15},
}


def candidate(**overrides):
    value = ExtremeCandidate(
        sample_id="x1", source_id="s1", domain="finance", recipe="open_schema_hard",
        source_records=[{"_record_key": "A", "annual_income": "82.6M", "employee_count": "420"}],
        base_text="The finalized annual income was 82.6M and the workforce was 420.",
        extreme_text="The finalized figure was 82.6M. Background context followed. The workforce later stood at 420.",
        instruction="Summarize the finalized financial scale and workforce size.",
        canonical_fields=["annual_income", "employee_count"], gold_values=["82.6M", "420"],
        evidence=[
            ExtremeEvidence("annual_income", "82.6M", "82.6M", "A", 1, 0, "A"),
            ExtremeEvidence("employee_count", "420", "420", "A", 3, 1, "A"),
        ],
        difficulty_factors={"open_schema", "retrieve", "long_distance"},
        provider_provenance={"provider": "deepseek_official", "model": "deepseek-v4-pro", "thinking": {"type": "enabled"}, "reasoning_effort": "high"},
    )
    for key, item in overrides.items():
        setattr(value, key, item)
    return value


def validator():
    return ExtremeCapabilityValidator(CONFIG)


def test_open_instruction_direct_header_leak_rejected():
    row = candidate(instruction="Extract annual_income and employee_count.")
    result = validator().open_schema(row, True)
    assert not result.passed and "CANONICAL_HEADER_LEAK" in result.reasons


def test_open_instruction_semantically_unrecoverable_rejected():
    result = validator().open_schema(candidate(instruction="Return the requested information."), False)
    assert not result.passed and "OPEN_SCHEMA_NOT_RECOVERABLE" in result.reasons


def test_missing_gold_value_rejected():
    row = candidate(extreme_text="Only the finalized figure 82.6M was stated.")
    assert not validator().fact_and_grounding(row).passed


def test_long_distance_rejects_all_evidence_in_one_sentence():
    row = candidate(evidence=[ExtremeEvidence("annual_income", "82.6M", "82.6M", "A", 2), ExtremeEvidence("employee_count", "420", "420", "A", 2)])
    spec = RecipeSpec(ExtremeRecipe.LONG_DISTANCE_BINDING, min_evidence_sentences=3, min_sentence_distance=2)
    assert not validator().long_distance(row, spec).passed


def test_long_distance_accepts_real_sentence_dispersion():
    row = candidate(evidence=[ExtremeEvidence("a", "82.6M", "82.6M", "A", 1), ExtremeEvidence("b", "420", "420", "A", 4), ExtremeEvidence("c", "x", "x", "A", 7)])
    spec = RecipeSpec(ExtremeRecipe.LONG_DISTANCE_BINDING, min_evidence_sentences=3, min_sentence_distance=2)
    assert validator().long_distance(row, spec).passed


def test_multi_record_cross_binding_rejected():
    row = candidate(
        source_records=[{"_record_key": "A"}, {"_record_key": "B"}],
        evidence=[ExtremeEvidence("revenue", "82.6M", "82.6M", "A", 1, bound_record_key="B"), ExtremeEvidence("revenue", "70M", "70M", "B", 2, bound_record_key="B")],
    )
    spec = RecipeSpec(ExtremeRecipe.MULTI_RECORD_BINDING, min_records=2)
    result = validator().multi_record(row, spec)
    assert not result.passed and "CROSS_RECORD_CONTAMINATION" in result.reasons


def test_valid_preliminary_distractor_preserves_gold():
    row = candidate(extreme_text="A preliminary estimate was 79M. The finalized figure was 82.6M. The workforce was 420.", distractors=[{"value": "79M", "semantic_related": True, "answer_unambiguous": True}])
    assert validator().distractors(row, 1).passed
    assert row.gold_values == ["82.6M", "420"]


def test_ambiguous_distractor_rejected():
    row = candidate(extreme_text="The figure was 79M or 82.6M, and the workforce was 420.", distractors=[{"value": "79M", "semantic_related": True, "answer_unambiguous": False}])
    assert "DISTRACTOR_MAKES_GOLD_AMBIGUOUS" in validator().distractors(row, 1).reasons


def test_composite_two_factors_rejected():
    row = candidate(difficulty_factors={"open_schema", "retrieve"})
    spec = RecipeSpec(ExtremeRecipe.COMPOSITE_HARD, min_difficulty_factors=3, require_open_schema=True, require_retrieve=True)
    assert not validator().composite(row, spec).passed


def test_composite_three_factors_passes():
    row = candidate(difficulty_factors={"open_schema", "retrieve", "long_distance"})
    spec = RecipeSpec(ExtremeRecipe.COMPOSITE_HARD, min_difficulty_factors=3, require_open_schema=True, require_retrieve=True)
    assert validator().composite(row, spec).passed


def test_cheap_gate_failure_makes_zero_naturalness_calls():
    row = candidate(extreme_text="No gold values here.")
    calls = 0
    def naturalness(_row):
        nonlocal calls
        calls += 1
        return {"status": "PASS"}
    branch = ExtremeBranch.from_config(CONFIG)
    spec = RecipeSpec(ExtremeRecipe.OPEN_SCHEMA_HARD, require_open_schema=True, require_retrieve=True)
    result, _trace = branch.process(row, spec, semantic_judge=lambda _row: True, naturalness_judge=naturalness)
    assert not result.accepted and calls == 0


def test_accepted_sample_keeps_official_provider_provenance():
    row = candidate()
    spec = RecipeSpec(ExtremeRecipe.OPEN_SCHEMA_HARD, require_open_schema=True, require_retrieve=True)
    result = validator().validate(row, spec, semantic_recoverable=True, naturalness_pass=True)
    assert result.accepted
    assert result.candidate.provider_provenance["provider"] == "deepseek_official"


def test_extreme_disabled_does_not_change_base_mock_output():
    source = SourceItem("s", "finance", "en", [{"_record_key": "A", "value": 7}])
    before = TextGenerator({"mode": "mock", "fep_mode": "off"}, object()).generate(source)
    config = yaml.safe_load(open("configs/augmentation/extreme_v1.yaml", encoding="utf-8"))
    assert config["enabled"] is False
    after = TextGenerator({"mode": "mock", "fep_mode": "off"}, object()).generate(source)
    assert before == after




def test_profile_is_json_serializable_shape():
    spec = RecipeSpec(ExtremeRecipe.OPEN_SCHEMA_HARD, require_open_schema=True, require_retrieve=True)
    profile = validator().validate(candidate(), spec, semantic_recoverable=True, naturalness_pass=True).profile.to_dict()
    assert profile["final_status"] == "ACCEPTED"
    assert {"schema_difficulty", "content_binding_difficulty", "structural_difficulty"} <= profile.keys()


def test_pilot_source_discovery_is_diverse_and_excludes_test_inputs(tmp_path, monkeypatch):
    config_root = tmp_path / "configs" / "sources" / "public"
    config_root.mkdir(parents=True)
    for index in range(10):
        (config_root / f"public_{index}.yaml").write_text(
            yaml.safe_dump({"domain": f"domain_{index}"}), encoding="utf-8"
        )
    (config_root / "evaluation_only.yaml").write_text(
        yaml.safe_dump({"domain": "excluded"}), encoding="utf-8"
    )

    def fake_load_sources(config, _root):
        domain = config["domain"]
        return [
            SourceItem(
                f"{domain}_{row_index}", domain, "en",
                [{"_record_key": str(row_index), "value": row_index}],
                {"fixture": True},
            )
            for row_index in range(4)
        ]

    monkeypatch.setattr(
        "reverseie.augmentation.extreme.runner.load_configured_sources",
        fake_load_sources,
    )
    rows = _public_sources(tmp_path, 20)
    assert len(rows) == len({row.source_id for row in rows}) == 20
    assert len({row.domain for row in rows}) >= 10
    assert all(not any(token in str(row.provenance.get("extreme_source_config", "")).lower() for token in ("odie", "evaluation", "stage2", "ablation")) for row in rows)
