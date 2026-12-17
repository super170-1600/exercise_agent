import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from reverseie.augmentation.competition_generation import CompetitionSchema, get_strategy
from reverseie.augmentation.competition_generation.row_sampling import NaturalRowDistractorSampler
from reverseie.augmentation.competition_generation.strategies import STRATEGIES

REQUIRED_METADATA = {"competition_type", "candidate_count", "target_row_id", "candidate_row_ids",
                     "source_row_indices", "field_overlap", "value_similarity", "entity_similarity",
                     "row_similarity", "difficulty_level"}


def product_data():
    rows = [
        {"name": "WHITE HEART HOLDER", "color": "Red", "price": 10.0, "category": "decor"},
        {"name": "WHITE HEART HANGER", "color": "Blue", "price": 10.1, "category": "decor"},
        {"name": "BLACK OFFICE CHAIR", "color": "Black", "price": 90.0, "category": "furniture"},
    ]
    schema = CompetitionSchema(tuple(rows[0]), ("price",), ("name",), category_fields=("category",))
    return rows, schema


@pytest.mark.parametrize("kind", ["value", "entity", "attribute_binding", "row", "tuple"])
def test_primary_types_preserve_gold_source_membership_bindings_metadata(kind):
    rows, schema = product_data()
    if kind == "tuple":
        rows = [{"name": "John", "age": 30, "city": "London"},
                {"name": "John", "age": 30, "city": "Paris"},
                {"name": "Mike", "age": 60, "city": "Rome"}]
        schema = CompetitionSchema(tuple(rows[0]), ("city",), ("name",))
    before = deepcopy(rows)
    result = get_strategy(kind).generate_candidates(rows[0], rows, schema)
    assert result.status == "ready"
    assert result.competition_type == kind
    assert result.target_candidate == before[0] and rows == before
    assert result.distractor_candidates
    assert all(candidate in before[1:] for candidate in result.distractor_candidates)
    assert REQUIRED_METADATA <= result.metadata.keys()
    assert result.metadata["candidate_count"] == 1 + len(result.distractor_candidates)
    assert len(result.metadata["candidate_row_ids"]) == result.metadata["candidate_count"]
    assert result.metadata["candidate_row_ids"][0] == result.metadata["target_row_id"]
    assert all(0 <= value <= 1 for key, value in result.difficulty_features.items() if key != "candidate_count")
    assert result.to_dict() == get_strategy(kind).generate_candidates(rows[0], rows, schema).to_dict()
    result.distractor_candidates[0]["new"] = "external mutation"
    assert rows == before


def test_value_entity_binding_have_distinct_eligibility_and_rankings():
    rows, schema = product_data()
    rows.insert(1, {"name": "GREEN DESK", "color": "Red", "price": 10.01, "category": "decor"})
    value = get_strategy("value", count=1).generate_candidates(rows[0], rows, schema)
    entity = get_strategy("entity", count=1).generate_candidates(rows[0], rows, schema)
    binding = get_strategy("attribute_binding", count=1).generate_candidates(rows[0], rows, schema)
    assert value.distractor_candidates[0]["name"] == "GREEN DESK"
    assert entity.distractor_candidates[0]["name"] == "WHITE HEART HANGER"
    assert binding.distractor_candidates[0]["color"] != rows[0]["color"]


def test_default_row_reuses_original_sampling_order():
    rows, schema = product_data()
    old = NaturalRowDistractorSampler().sample(rows, rows[0], schema.fields, schema.target_fields,
                                               entity_fields=schema.entity_fields)
    new = get_strategy("row").generate_candidates(rows[0], rows, schema)
    assert [new.target_candidate, *new.distractor_candidates] == old


@pytest.mark.parametrize("kind,rows,schema", [
    ("schema", [{"product": "A", "cost": 8, "price": 10}, {"product": "B", "cost": 10, "price": 12}],
     CompetitionSchema(("product", "cost", "price"), ("price",), ("product",), schema_groups=(("cost", "price"),))),
    ("temporal", [{"product": "A", "year": 2023, "revenue": 100}, {"product": "A", "year": 2024, "revenue": 150}],
     CompetitionSchema(("product", "year", "revenue"), ("revenue",), ("product",), temporal_fields=("year",))),
    ("relation", [{"subject": "Drug A", "predicate": "interacts", "object": "Drug B"},
                  {"subject": "Drug A", "predicate": "interacts", "object": "Drug C"}],
     CompetitionSchema(("subject", "predicate", "object"), ("object",), ("subject",),
                       relation_fields=("subject", "predicate", "object"))),
])
def test_schema_temporal_relation_use_explicit_real_structure(kind, rows, schema):
    result = get_strategy(kind).generate_candidates(rows[0], rows, schema)
    assert result.status == "ready" and result.distractor_candidates == [rows[1]]
    assert result.target_candidate == rows[0]
    assert REQUIRED_METADATA <= result.metadata.keys()


@pytest.mark.parametrize("kind", ["schema", "temporal", "relation"])
def test_missing_semantic_configuration_skips(kind):
    rows, schema = product_data()
    result = get_strategy(kind).generate_candidates(rows[0], rows, schema)
    assert result.status == "skipped" and result.skip_reason
    assert result.distractor_candidates == []


def test_five_difficulty_levels_are_real_filters_not_labels():
    rows, schema = product_data()
    rows.append({"name": "WHITE HEART HILDER", "color": "Red", "price": "10.2", "category": "decor"})
    level1 = get_strategy("value", count=20, difficulty_level=1, seed=7).generate_candidates(rows[0], rows, schema)
    assert any(isinstance(r["price"], str) for r in level1.distractor_candidates)
    assert level1.to_dict() == get_strategy("value", count=20, difficulty_level=1, seed=7).generate_candidates(rows[0], rows, schema).to_dict()
    level2 = get_strategy("value", count=20, difficulty_level=2).generate_candidates(rows[0], rows, schema)
    assert all(type(r["price"]) is float for r in level2.distractor_candidates)
    assert any(r["category"] == "furniture" for r in level2.distractor_candidates)
    level3 = get_strategy("value", count=20, difficulty_level=3).generate_candidates(rows[0], rows, schema)
    assert all(r["category"] == "decor" for r in level3.distractor_candidates)
    level4 = get_strategy("value", count=20, difficulty_level=4).generate_candidates(rows[0], rows, schema)
    assert all(f["value_similarity"] >= schema.high_similarity for f in level4.metadata["candidate_features"])
    level5 = get_strategy("value", count=20, difficulty_level=5).generate_candidates(rows[0], rows, schema)
    assert level5.status == "skipped"  # different color keeps row similarity below 0.9
    rows.append({**rows[0], "name": "WHITE HEART HILDER", "price": 10.01})
    level5 = get_strategy("value", difficulty_level=5).generate_candidates(rows[0], rows, schema)
    assert level5.status == "ready"
    assert all(f["row_similarity"] >= schema.near_duplicate_similarity for f in level5.metadata["candidate_features"])


def test_level3_requires_category_and_no_candidate_never_fabricates():
    rows, schema = product_data()
    result = get_strategy("value", difficulty_level=3).generate_candidates(rows[0], rows, replace(schema, category_fields=()))
    assert result.skip_reason == "ENTITY_CATEGORY_FIELDS_REQUIRED"
    empty = get_strategy("value").generate_candidates(rows[0], [rows[0]], schema)
    assert empty.distractor_candidates == [] and empty.metadata["candidate_count"] == 1
    assert all(value is None for key, value in empty.difficulty_features.items() if key != "candidate_count")


@pytest.mark.parametrize("options", [{"difficulty_level": 0}, {"difficulty_level": True}, {"count": -1}, {"seed": "x"}])
def test_invalid_strategy_options_rejected(options):
    with pytest.raises(ValueError):
        get_strategy("row", **options)


def test_unknown_type_and_invalid_schema_rejected():
    with pytest.raises(ValueError):
        get_strategy("random_synthetic")
    with pytest.raises(ValueError):
        CompetitionSchema(("name", "age"), ("age",), ("name",), category_fields=("missing",))


def parent_for(rows, schema, kind):
    target = schema.target_fields[0]
    return {"sample_id": "structured-test", "source_table": rows, "target_row": rows[0],
            "selected_schema": list(schema.fields), "target_fields": list(schema.target_fields),
            "entity_fields": list(schema.entity_fields), "target": target,
            "gold": {"value": str(rows[0][target])}, "value_type": "number",
            "instruction": f"Extract {target} for {rows[0][schema.entity_fields[0]]}.",
            "base_source_text": f"The record for {rows[0][schema.entity_fields[0]]} has {target} {rows[0][target]}.",
            "competition_type": kind}










def test_binding_supports_multiple_target_attributes():
    rows, schema = product_data()
    result = get_strategy("attribute_binding").generate_candidates(
        rows[0], rows, replace(schema, target_fields=("price", "color")))
    assert result.status == "ready" and rows[1] in result.distractor_candidates


def test_two_column_tuple_competition_is_supported():
    rows = [{"name": "John", "city": "London"}, {"name": "John", "city": "Paris"}]
    schema = CompetitionSchema(("name", "city"), ("city",), ("name",))
    result = get_strategy("tuple").generate_candidates(rows[0], rows, schema)
    assert result.distractor_candidates == [rows[1]]
