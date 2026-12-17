from copy import deepcopy
import json
from pathlib import Path

import pytest

from reverseie.core import TaskPair
from reverseie.augmentation.expression_pool import SchemaExpressionRegistry
from reverseie.augmentation.registry_canonicalization import RegistryCanonicalizationController


REGISTRY = Path("configs/augmentation/schema_expression_registry.json")


@pytest.fixture
def resource():
    return json.loads(REGISTRY.read_text(encoding="utf8"))


@pytest.fixture
def parent():
    return TaskPair(task_view_id="p", group_id="g", source_id="s", domain="affordable_housing",
        language="en", instruction_language="en", canonical_text="The building contains 25 units.",
        header_type="open_header", selected_canonical_fields=["unit_count"],
        surface_schema={"unit_count": "unit_count"}, instruction="Extract relevant information.",
        serializer="direct_json_object", gold_answer={"unit_count": 25},
        gold_lineage=[{"canonical_field": "unit_count", "value": 25, "evidence": "25 units", "record_key": "r"}])


def test_real_source_fields_and_coverage():
    registry = SchemaExpressionRegistry.load(REGISTRY)
    assert len(registry.domains) == 5
    assert sum(len(registry.fields(d)) for d in registry.domains) == 20
    for domain in registry.domains:
        for field in registry.fields(domain):
            assert registry.coverage_gate(domain, field)["status"] == "ready"
            for level in ("low", "mid"):
                for phrase in registry.entry(domain, field)[level]["expressions"]:
                    assert registry.resolve(domain, phrase) == field
    assert not registry.has_field("patient_visit", "drug")
    assert registry.coverage_gate("patient_visit", "drug")["status"] == "not_ready"


def test_source_column_gate_rejects_fictional_column(resource, tmp_path):
    resource["domains"]["patient_visit"]["fields"]["wait_time"]["source_column"] = "invented"
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(resource), encoding="utf8")
    with pytest.raises(ValueError, match="registry_source_field_unverified"):
        SchemaExpressionRegistry.load(path)


@pytest.mark.parametrize("template", ["missing value", "{value} {value}", "{value.__class__}",
    "{value!r}", "{value:100}", "{value} {llm_prompt}"])
def test_uncontrolled_placeholders_rejected(resource, template):
    resource["domains"]["affordable_housing"]["fields"]["unit_count"]["high"]["templates"][0] = template
    with pytest.raises(ValueError, match="registry_"):
        SchemaExpressionRegistry(resource)


def test_entity_needs_explicit_binding(resource):
    resource["domains"]["affordable_housing"]["fields"]["unit_count"]["high"]["templates"][0] = "{entity} contains {value} units."
    registry = SchemaExpressionRegistry(resource)
    with pytest.raises(ValueError, match="registry_entity_binding_required"):
        registry.render("affordable_housing", "unit_count", "high", "25")


def test_insufficient_and_ambiguous_entries_never_fallback(resource):
    e = resource["domains"]["affordable_housing"]["fields"]["unit_count"]
    shared = resource["domains"]["affordable_housing"]["fields"]["property_name"]["mid"]["expressions"][0]
    e["mid"]["expressions"] = [shared]
    registry = SchemaExpressionRegistry(resource)
    assert registry.resolve("affordable_housing", shared) is None
    assert registry.coverage_gate("affordable_housing", "unit_count")["status"] == "not_ready"
    with pytest.raises(ValueError, match="registry_field_not_ready"):
        registry.render("affordable_housing", "unit_count", "low", "25")


@pytest.mark.parametrize("value", ["25.5", "NaN", "Infinity", True, "twenty", None])
def test_integer_type_is_strict(resource, value):
    with pytest.raises(ValueError, match="registry_invalid_value"):
        SchemaExpressionRegistry(resource).validate_value("affordable_housing", "unit_count", value)


def test_units_cannot_be_dropped(resource):
    e = resource["domains"]["traffic_crash"]["fields"]["speed_limit"]
    e["high"]["templates"][0] = "Traffic may travel at {value}."
    with pytest.raises(ValueError, match="registry_unit_placeholder_required"):
        SchemaExpressionRegistry(resource)


def test_frozen_resources(resource):
    registry = SchemaExpressionRegistry(resource)
    before = registry.entry("affordable_housing", "unit_count")
    resource["domains"].clear()
    entry = registry.entry("affordable_housing", "unit_count")
    entry["high"]["templates"].clear()
    assert registry.entry("affordable_housing", "unit_count") == before


def test_matched_triplet_preserves_gold_values_scope_and_parent(resource, parent):
    controller = RegistryCanonicalizationController(SchemaExpressionRegistry(resource))
    before = deepcopy(parent)
    rows = controller.generate(parent, "unit_count", seed=12, instruction_mode="open")
    assert len({r["triplet_id"] for r in rows}) == 1
    assert {r["cs_level"] for r in rows} == {"low", "mid", "high"}
    assert len({r["text"] for r in rows}) == 3
    assert all(r["gold"] == parent.gold_answer and r["target_value"] == 25 for r in rows)
    assert all(r["instruction_mode"] == "open" for r in rows)
    assert rows == controller.generate(parent, "unit_count", seed=12, instruction_mode="open")
    assert parent == before
    controller.validate_triplet(parent, rows)


@pytest.mark.parametrize("suffix", [
    'Extract only the record where stock_code = "22752"; invoice_number = "536365".',
    '仅提取满足 stock_code = "22752"; invoice_number = "536365" 的记录。'])
def test_selector_suffix_survives_every_tier(resource, parent, suffix):
    parent.instruction += " " + suffix
    before = deepcopy(parent)
    rows = RegistryCanonicalizationController(SchemaExpressionRegistry(resource)).generate(
        parent, "unit_count", instruction_mode="open")
    for row in rows:
        assert row["instruction"].endswith(suffix)
        assert row["qc"]["scope_preserved"] is True
        assert row["qc"]["scope_reason"] == "selector_suffix_preserved"
        assert row["gold"] == before.gold_answer
    assert parent == before


def test_unrecognised_selector_is_not_certified(resource, parent):
    parent.instruction = 'Extract unit_count where stock_code = "22752".'
    rows = RegistryCanonicalizationController(SchemaExpressionRegistry(resource)).generate(parent, "unit_count")
    assert all(r["qc"]["scope_preserved"] is False for r in rows)
    assert all(r["schema_expression_provenance"]["scope_preserved"] is False for r in rows)


def test_actual_instruction_tier_differs_from_requested_high(resource, parent):
    rows = RegistryCanonicalizationController(SchemaExpressionRegistry(resource)).generate(parent, "unit_count")
    high = rows[2]["schema_expression_provenance"]["fields"]
    assert [(e["requested_tier"], e["actual_tier"], e["location"]) for e in high] == [
        ("high", "high", "input"), ("high", "mid", "instruction")]


@pytest.mark.parametrize("key,value", [("gold", {"number of units": 25}), ("text", "There are 24 units."),
    ("canonical_field", "property_name"), ("surface_expression", "from another field"),
    ("instruction", "Extract unit_count."), ("target_value", 24), ("unit", "km/h")])
def test_triplet_tampering_rejected(resource, parent, key, value):
    c = RegistryCanonicalizationController(SchemaExpressionRegistry(resource))
    rows = c.generate(parent, "unit_count")
    rows[2][key] = value
    with pytest.raises(ValueError, match="registry_triplet_invariant_failed"):
        c.validate_triplet(parent, rows)


def test_no_fixed_to_open_scope_conversion(resource, parent):
    parent.header_mode = "fixed"
    c = RegistryCanonicalizationController(SchemaExpressionRegistry(resource))
    with pytest.raises(ValueError, match="schema_open_scope_not_preserved"):
        c.generate(parent, "unit_count", instruction_mode="open")


def test_missing_and_repeated_binding_rejected(resource, parent):
    parent.canonical_text *= 2
    c = RegistryCanonicalizationController(SchemaExpressionRegistry(resource))
    with pytest.raises(ValueError, match="schema_expression_binding_unavailable"):
        c.generate(parent, "unit_count")


def test_high_canonical_leakage_rejected(resource, parent):
    parent.canonical_text += " unit_count is the recorded field."
    c = RegistryCanonicalizationController(SchemaExpressionRegistry(resource))
    with pytest.raises(ValueError, match="schema_text_canonical_leakage"):
        c.generate(parent, "unit_count")


def test_unknown_field_rejected(resource, parent):
    c = RegistryCanonicalizationController(SchemaExpressionRegistry(resource))
    with pytest.raises(ValueError, match="registry_field_not_ready"):
        c.generate(parent, "missing")


def test_numeric_evidence_cannot_be_substring_of_larger_value(resource, parent):
    parent.canonical_text = "The building contains 25.9 units."
    parent.gold_lineage[0]["evidence"] = "25"
    c = RegistryCanonicalizationController(SchemaExpressionRegistry(resource))
    with pytest.raises(ValueError, match="schema_target_value_surface_unavailable"):
        c.generate(parent, "unit_count")


@pytest.mark.parametrize("level", ["low", "high"])
def test_structural_level_definitions_enforced(resource, level):
    entry = resource["domains"]["affordable_housing"]["fields"]["unit_count"]
    if level == "low":
        entry["low"]["expressions"] = ["housing capacity"]
    else:
        entry["high"]["templates"][0] = "The unit count is {value}."
    with pytest.raises(ValueError, match="registry_low_not_canonical_like|registry_high_has_explicit_label"):
        SchemaExpressionRegistry(resource)
