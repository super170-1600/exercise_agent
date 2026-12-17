from copy import deepcopy
from dataclasses import replace

import pytest

from reverseie.core import TaskPair
from reverseie.augmentation.expression_pool import SchemaMapper
from reverseie.augmentation.schema_canonicalization import SchemaCanonicalizationController


@pytest.fixture
def fixture():
    mapper = SchemaMapper({"temperature_c": {"expressions": ["temperature", "ambient temperature", "air temperature"]}})
    rules = {"temperature_c": {"source_labels": ["temperature"], "low": ["temperature_c"],
        "mid": ["ambient temperature", "air temperature"], "high": ["ambient temperature"],
        "high_predicates": {" was ": " registered "}, "suffixes": [" C"]}}
    parent = TaskPair(task_view_id="parent", group_id="g", source_id="s", domain="air",
        language="en", instruction_language="en", canonical_text="The temperature was 25 C.",
        header_type="open_header", selected_canonical_fields=["temperature_c"],
        surface_schema={"temperature_c": "temperature_c"}, instruction="Extract relevant information.",
        serializer="direct_json_object", gold_answer={"temperature_c": 25},
        gold_lineage=[{"canonical_field": "temperature_c", "value": 25, "evidence": "temperature was 25 C", "record_key": "r"}])
    return parent, SchemaCanonicalizationController(mapper, rules)


def generate(fixture, difficulty="mid", mode="open_schema", seed=1):
    parent, controller = fixture
    return controller.augment(parent, ["temperature_c"], difficulty=difficulty,
                              augmentation_mode=mode, seed=seed)


@pytest.mark.parametrize("difficulty", ["low", "mid", "high"])
def test_roundtrip_gold_values_and_no_parent_mutation(fixture, difficulty):
    parent, controller = fixture
    before = deepcopy(parent)
    result = generate(fixture, difficulty)
    assert result.gold == parent.gold_answer
    assert result.text != parent.canonical_text
    assert "25 C" in result.text
    assert controller.mapper.resolve(result.schema_mappings[0]["surface"]) == "temperature_c"
    assert parent == before
    controller.validate(parent, result)
    if difficulty == "high":
        assert result.text == "The ambient temperature registered 25 C."


@pytest.mark.parametrize("ambiguous", [False, True])
def test_unknown_or_ambiguous_expression_rejected(fixture, ambiguous):
    parent, controller = fixture
    controller.rules["temperature_c"]["mid"] = ["shared"]
    bags = {"temperature_c": {"expressions": ["shared"]}, "other": {"expressions": ["shared"]}} if ambiguous else {}
    controller.mapper = SchemaMapper(bags)
    with pytest.raises(ValueError, match="schema_expression_roundtrip_failed"):
        generate(fixture)


def test_gold_change_rejected(fixture):
    parent, controller = fixture
    result = generate(fixture)
    with pytest.raises(ValueError, match="schema_gold_invariant_failed"):
        controller.validate(parent, replace(result, gold={"ambient temperature": 25}))


@pytest.mark.parametrize("text", ["The ambient temperature was 24 C.", "The ambient temperature was about 25 C."])
def test_value_or_qualifier_change_rejected(fixture, text):
    parent, controller = fixture
    with pytest.raises(ValueError, match="schema_gold_value_not_preserved|schema_uncontrolled_text_change"):
        controller.validate(parent, replace(generate(fixture), text=text))


def test_open_instruction_leakage_rejected(fixture):
    parent, controller = fixture
    with pytest.raises(ValueError, match="schema_instruction_canonical_leakage"):
        controller.validate(parent, replace(generate(fixture), instruction="Extract temperature_c."))


def test_high_text_leakage_rejected(fixture):
    parent, controller = fixture
    with pytest.raises(ValueError, match="schema_text_canonical_leakage"):
        controller.validate(parent, replace(generate(fixture, "high"), text="temperature_c was 25 C."))


def test_seed_reproducible(fixture):
    assert generate(fixture, seed=123).to_dict() == generate(fixture, seed=123).to_dict()


def test_extra_fact_even_with_forged_edit_rejected(fixture):
    parent, controller = fixture
    result = generate(fixture)
    audit = deepcopy(result.audit)
    audit["edit"]["after"] = "An unrelated observation occurred. " + audit["edit"]["after"]
    edit = audit["edit"]
    text = parent.canonical_text[:edit["start"]] + edit["after"] + parent.canonical_text[edit["end"]:]
    with pytest.raises(ValueError, match="schema_uncontrolled_text_change"):
        controller.validate(parent, replace(result, audit=audit, text=text))


def test_fixed_to_generic_open_scope_rejected(fixture):
    fixture[0].header_mode = "fixed"
    with pytest.raises(ValueError, match="schema_open_scope_not_preserved"):
        generate(fixture)


@pytest.mark.parametrize("failure", ["absent", "repeated", "wrong_value"])
def test_binding_must_be_unique_and_match_gold(fixture, failure):
    parent, _ = fixture
    if failure == "absent":
        parent.gold_lineage[0]["evidence"] = "not present"
    elif failure == "repeated":
        parent.canonical_text *= 2
    else:
        parent.gold_lineage[0]["value"] = 24
    with pytest.raises(ValueError, match="schema_expression_binding_unavailable"):
        generate(fixture)


@pytest.mark.parametrize("difficulty,mode", [("invalid", "open_schema"), ("low", "invalid")])
def test_invalid_configuration(fixture, difficulty, mode):
    with pytest.raises(ValueError, match="invalid_schema"):
        generate(fixture, difficulty, mode)
