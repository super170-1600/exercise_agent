"""Registry-native scores, all-fields coverage, and final realization binding."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pytest

from reverseie.augmentation.expression_pool import SchemaExpressionRegistry, SchemaMapper
from reverseie.complexity import IEComplexityAnalyzer, ObservableSample
from reverseie.complexity.schema_expression import expression_provenance, task_digest

DOMAIN = "affordable_housing"
FIELDS = ("unit_count", "property_name", "management_company")
VALUES = (25, "Elm Homes", "Acme")


def registry():
    return SchemaExpressionRegistry(json.loads(Path(
        "configs/augmentation/schema_expression_registry.json").read_text(encoding="utf8")))


def case(tiers):
    reg = registry()
    text, evidence, gold, explicit = "", [], {}, []
    for field, value, tier in zip(FIELDS, VALUES, tiers):
        gold[field] = value
        if tier == "canonical":
            explicit.append(field)
            text += f"{field}: {value}. "
            continue
        rendered, expression = reg.render(DOMAIN, field, tier, str(value))
        evidence.append({"canonical_field": field, "requested_tier": tier,
            "actual_tier": tier, "expression": expression, "location": "input",
            "start": len(text), "end": len(text) + len(rendered), "surface": rendered,
            "realization": "template", "value_surface": str(value)})
        text += rendered + ". "
    task = ObservableSample(text, "Extract " + ", ".join(explicit) + "." if explicit else
        "Extract relevant information.", gold, DOMAIN, "fixed_header" if explicit else "open_header")
    return reg, task, expression_provenance(task, reg, evidence, scope_preserved=True)


def score(reg, task, provenance):
    return IEComplexityAnalyzer(schema_registry=reg).analyze_primary_schema(
        task, expression_provenance=provenance)


@pytest.mark.parametrize("tier,expected", [("canonical", 0), ("low", 1/3), ("mid", 2/3), ("high", 1)])
def test_single_field_tiers(tier, expected):
    reg, task, p = case([tier])
    before = deepcopy((task, p))
    result = score(reg, task, p)
    assert result["value"] == pytest.approx(expected)
    assert result["field_scores"] == {"unit_count": expected}
    assert result["max_field_score"] == expected
    assert result["tier_counts"][tier] == 1
    assert (task, p) == before


@pytest.mark.parametrize("tiers,expected", [(["canonical", "low"], 1/6),
    (["low", "mid", "high"], 2/3), (["canonical", "low", "high"], 4/9)])
def test_mixed_mean_and_complete_audit(tiers, expected):
    reg, task, p = case(tiers)
    result = score(reg, task, p)
    assert result["value"] == pytest.approx(expected)
    assert result["field_count"] == len(tiers)
    assert result["max_field_score"] == max(result["field_scores"].values())
    assert result["tier_counts"] == {t: tiers.count(t) for t in ("canonical", "low", "mid", "high")}
    assert result["missing_fields"] == []


def test_partial_coverage_never_averages_subset():
    reg, task, p = case(["canonical", "low", "high"])
    p["fields"].pop()
    result = score(reg, task, p)
    assert result["value"] is None
    assert result["missing_fields"] == ["management_company"]
    assert result["max_field_score"] is None
    assert len(result["field_scores"]) == 2


def test_missing_mapper_and_unknown_field():
    reg, task, p = case(["low"])
    assert IEComplexityAnalyzer().analyze_primary_schema(task)["value"] is None
    unknown = replace(task, gold={"invented": 25})
    assert score(reg, unknown, p)["reason"] == "gold_schema_not_known_canonical"


def test_visible_alias_without_provenance_is_not_a_tier():
    reg, task, p = case(["low"])
    assert score(reg, task, None)["reason"] == "missing_schema_expression_provenance"
    del p["fields"][0]["actual_tier"]
    assert score(reg, task, p)["reason"] == "schema_expression_tier_missing"


@pytest.mark.parametrize("key,value,reason", [
    ("actual_tier", "high", "schema_expression_tier_mismatch"),
    ("start", -1, "schema_expression_span_mismatch"),
    ("surface", "invented", "schema_expression_span_mismatch"),
    ("value_surface", "999", "schema_expression_gold_mismatch"),
    ("realization", "guess", "schema_expression_provenance_invalid")])
def test_tampered_evidence_is_unavailable(key, value, reason):
    reg, task, p = case(["low"])
    p["fields"][0][key] = value
    assert score(reg, task, p)["reason"] == reason


@pytest.mark.parametrize("key,value,reason", [
    ("registry_sha256", "bad", "schema_expression_registry_mismatch"),
    ("visible_task_sha256", "bad", "schema_expression_task_mismatch"),
    ("scope_preserved", False, "schema_expression_scope_unverified"),
    ("fields", {}, "schema_expression_provenance_invalid")])
def test_envelope_binding(key, value, reason):
    reg, task, p = case(["low"])
    p[key] = value
    assert score(reg, task, p)["reason"] == reason


def test_ambiguous_mapper_never_picks_field():
    reg, task, p = case(["low"])
    alias = p["fields"][0]["expression"]
    mapper = SchemaMapper({"unit_count": {"expressions": [alias]}, "other": {"expressions": [alias]}})
    result = IEComplexityAnalyzer(schema_mapper=mapper, schema_registry=reg).analyze_primary_schema(
        task, expression_provenance=p)
    assert result["reason"] == "schema_expression_mapping_ambiguous"


def test_multiple_actual_expressions_are_not_resolved_by_requested_tier():
    reg, task, p = case(["high"])
    phrase = reg.entry(DOMAIN, "unit_count")["mid"]["expressions"][0]
    task = replace(task, instruction="Extract " + phrase + ".", header_mode="fixed_header")
    p["visible_task_sha256"] = task_digest(task)
    p["fields"].append({"canonical_field": "unit_count", "requested_tier": "high",
        "actual_tier": "mid", "expression": phrase, "location": "instruction", "start": 8,
        "end": 8 + len(phrase), "surface": phrase, "realization": "phrase"})
    assert score(reg, task, p)["reason"] == "schema_expression_ambiguous"


def test_actual_tier_not_requested_tier_controls_score():
    reg, task, p = case(["low"])
    p["fields"][0]["requested_tier"] = "high"
    assert score(reg, task, p)["value"] == pytest.approx(1/3)


def test_fixed_header_is_not_unconditional_zero():
    reg, task, p = case(["high"])
    task = replace(task, header_mode="fixed_header")
    p["visible_task_sha256"] = task_digest(task)
    assert score(reg, task, p)["value"] == 1


def test_selector_field_name_is_not_explicit_output_schema():
    reg, task, p = case(["high"])
    task = replace(task, header_mode="fixed_header", instruction='Extract information. Extract only the record where unit_count = 25.')
    p["visible_task_sha256"] = task_digest(task)
    assert score(reg, task, p)["value"] == 1


def test_observable_ignores_even_hostile_hidden_provenance():
    class Hidden:
        def __getattribute__(self, name):
            raise AssertionError("hidden provenance was read")
    reg, task, p = case(["low"])
    analyzer = IEComplexityAnalyzer(schema_registry=reg)
    assert analyzer.analyze_primary_schema(task, expression_provenance=Hidden(), mode="observable")["value"] is None
    assert analyzer.analyze(task, provenance=Hidden(), mode="observable").primary_metrics["C_S"] is None


def test_high_template_collision_across_fields():
    raw = json.loads(Path("configs/augmentation/schema_expression_registry.json").read_text(encoding="utf8"))
    reg, task, p = case(["high"])
    raw["domains"][DOMAIN]["fields"]["property_name"]["high"]["templates"].append(p["fields"][0]["expression"])
    reg = SchemaExpressionRegistry(raw)
    p["registry_sha256"] = reg.digest
    assert score(reg, task, p)["reason"] == "schema_expression_mapping_ambiguous"
