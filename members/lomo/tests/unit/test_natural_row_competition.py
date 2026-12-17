from copy import deepcopy
import json

import pytest

from reverseie.augmentation.competition_generation.row_sampling import NaturalRowDistractorSampler
from reverseie.augmentation.competition_generation.implementation import build_competition_plan, render_competition_pair


def parent():
    rows = [{"name": "Alice", "age": 31, "city": "Paris"},
            {"name": "Bob", "age": 32, "city": "Lyon"},
            {"name": "Carol", "age": 49, "city": "Nice"}]
    return dict(source_table=rows, target_row=rows[0], selected_schema=["name", "age", "city"],
                target_fields=["age"], entity_fields=["name"], target="age",
                instruction="Extract age for Alice.", gold={"value": "31"},
                value_type="number", sample_id="row-example",
                base_source_text="Alice is 31 years old and lives in Paris.")


def test_sampling_preserves_whole_rows_and_prefers_close_values():
    original = parent()
    snapshot = deepcopy(original)
    sampler = NaturalRowDistractorSampler()
    rows = sampler.sample(original["source_table"], original["target_row"], original["selected_schema"],
                          original["target_fields"], entity_fields=["name"], count=1)
    assert rows == original["source_table"][:2]
    rows[1]["city"] = "changed"
    assert original == snapshot


def test_sampling_excludes_target_duplicate_missing_wrong_type_and_same_entity():
    source = parent()
    rows = source["source_table"]
    rows.extend([deepcopy(rows[0]), deepcopy(rows[1]), {"name": "Dora", "age": "30", "city": "Paris"},
                 {"name": "Eve", "age": 30}, {"name": "Alice", "age": 30, "city": "London"}])
    result = NaturalRowDistractorSampler().sample(rows, rows[0], source["selected_schema"], ["age"],
                                                   entity_fields=["name"], count=10)
    assert [r["name"] for r in result] == ["Alice", "Bob", "Carol"]


def test_target_must_be_a_real_source_row_and_have_entity_fields():
    with pytest.raises(ValueError, match="belong"):
        NaturalRowDistractorSampler().sample([], {"name": "Alice", "age": 31},
                                             ["name", "age"], ["age"], entity_fields=["name"])
    with pytest.raises(ValueError, match="entity fields"):
        NaturalRowDistractorSampler().sample([], {}, ["age"], ["age"], entity_fields=[])










def test_paired_generation_keeps_original_plan_and_export_contract():
    source = parent()
    plan = build_competition_plan(source)
    assert set(plan.to_dict()) == {"sample_id", "target", "instruction", "gold", "competitors",
                                  "operator", "value_type", "plan_status", "metadata"}
    rendered = render_competition_pair(plan)
    for text in (rendered.control_text, rendered.competition_text):
        assert 'name = "Alice"; age = 31; city = "Paris"' in text
        assert 'name = "Bob"; age = 32; city = "Lyon"' in text
