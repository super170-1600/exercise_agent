import ast
import json
from copy import deepcopy
from pathlib import Path

import pytest

from reverseie.augmentation.competition_generation import (
    CompetitionContext, CompetitionSchema, get_pattern, render_context,
)
from reverseie.augmentation.competition_generation.patterns import PATTERNS
from reverseie.augmentation.competition_generation.strategies import CompetitionSample, get_strategy
from reverseie.core import Fact
from reverseie.pairing.tasks.gold_builder import GoldBuilder

ROOT = Path(__file__).resolve().parents[2]


def fixture():
    rows = [
        {"name": "WHITE HEART HOLDER", "color": "Red", "price": 10.0},
        {"name": "WHITE HEART HANGER", "color": "Blue", "price": 10.1},
    ]
    schema = CompetitionSchema(tuple(rows[0]), ("price",), ("name",))
    return rows, schema


def test_context_contract_describes_inputs_not_errors_or_answers():
    rows, schema = fixture()
    context = get_pattern("attribute_binding").generate_context(rows[0], rows, schema)
    assert isinstance(context, CompetitionContext)
    payload = context.to_dict()
    assert set(payload) == {"competition_pattern", "target_record", "context_records",
                            "difficulty_features", "metadata", "status", "skip_reason"}
    assert payload["competition_pattern"] == "attribute_binding"
    assert payload["target_record"] == rows[0]
    assert payload["context_records"] == [rows[1]]
    assert payload["difficulty_features"]["candidate_count"] == 2
    assert payload["metadata"]["context_purpose"] == "input_difficulty"
    forbidden = {"error_type", "negative_output", "gold_output", "sample_type",
                 "wrong_candidate", "distractor_candidates", "target_candidate"}
    assert forbidden.isdisjoint(payload)
    assert forbidden.isdisjoint(payload["metadata"])


def test_context_changes_text_only_gold_builder_uses_target_facts():
    rows, schema = fixture()
    before = deepcopy(rows)
    facts = [Fact("target_price", "target", "price", rows[0]["price"], str(rows[0]["price"]))]
    gold_before, lineage_before = GoldBuilder().build(facts, {"price": "price"}, "direct_json_object")
    context = get_pattern("attribute_binding").generate_context(rows[0], rows, schema)
    text = render_context(context)
    assert 'name = "WHITE HEART HOLDER"; color = "Red"; price = 10.0' in text
    assert 'name = "WHITE HEART HANGER"; color = "Blue"; price = 10.1' in text
    gold_after, lineage_after = GoldBuilder().build(facts, {"price": "price"}, "direct_json_object")
    assert gold_before == gold_after == {"price": 10.0}
    assert lineage_before == lineage_after
    assert rows == before and context.context_records[0] in rows[1:]


@pytest.mark.parametrize("rendering", ["row_concat", "template_fusion", "llm_fusion"])
def test_rendering_keeps_input_context_immutable(rendering):
    rows, schema = fixture()
    context = get_pattern("row").generate_context(rows[0], rows, schema)
    before = context.to_dict()
    text = render_context(context, competition_strategy=rendering,
                          rewrite_fn=lambda *_: '{"order":[1,0]}')
    assert isinstance(text, str) and "10.0" in text and "10.1" in text
    assert context.to_dict() == before


def test_legacy_names_are_aliases_not_parallel_error_generators():
    rows, schema = fixture()
    old = get_strategy("row").generate_candidates(rows[0], rows, schema)
    new = get_pattern("row").generate_context(rows[0], rows, schema)
    assert CompetitionSample is CompetitionContext
    assert old.to_dict() == new.to_dict()
    assert old.target_candidate == new.target_record
    assert old.distractor_candidates == new.context_records
    assert old.competition_type == new.competition_pattern


def parent():
    rows, schema = fixture()
    return {"sample_id": "context-test", "source_table": rows, "target_row": rows[0],
            "selected_schema": list(schema.fields), "target_fields": ["price"],
            "entity_fields": ["name"], "target": "price", "gold": {"value": "10.0"},
            "instruction": "Extract price for WHITE HEART HOLDER.",
            "base_source_text": "WHITE HEART HOLDER costs 10.0.",
            "competition_pattern": "attribute_binding", "value_type": "number"}








def test_pattern_modules_do_not_depend_on_negative_or_calibration_modules():
    directory = ROOT / "src/reverseie/augmentation/competition_generation/patterns"
    for path in directory.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                assert not any(term in (node.module or "") for term in ("negative_generator", "evaluation", "taxonomy"))
            elif isinstance(node, ast.Import):
                assert not any(term in alias.name for alias in node.names for term in ("negative_generator", "evaluation", "taxonomy"))


def test_unavailable_context_never_becomes_wrong_output():
    rows, schema = fixture()
    context = get_pattern("row").generate_context(rows[0], [rows[0]], schema)
    assert context.status == "skipped" and context.context_records == []
    with pytest.raises(ValueError, match="NOT_READY"):
        render_context(context)
    assert "negative_output" not in context.to_dict()


def test_all_eight_input_patterns_remain_registered():
    assert set(PATTERNS) == {"value", "entity", "attribute_binding", "row", "tuple", "schema", "temporal", "relation"}
