"""Primary research profile and the retained historical measurement contract."""
from copy import deepcopy
import json

import pytest

from reverseie.augmentation.expression_pool import SchemaMapper, ExpressionPool, ExpressionCandidate
from reverseie.complexity import IEComplexityAnalyzer, ObservableSample
from reverseie.complexity.contracts import ComplexityResult, LEGACY_METRICS
from reverseie.dataset.exporting.complexity import read_complexity_sidecar, sidecar_row, write_sidecar


def mapper():
    return SchemaMapper({"unit_count": {"pool_id": "bag_unit_count", "expressions": ["number of units", "total units", "apartment count"], "counts": [3, 2, 1]},
                         "speed_limit": {"expressions": ["posted speed"]},
                         "damage_level": {"expressions": ["damage category"]},
                         "drug": {"expressions": ["medication"]}})


def sample(instruction="Extract unit_count.", header="fixed"):
    return ObservableSample("The number of units is 20.", instruction, {"unit_count": 20}, "housing", header)


def test_primary_two_all_seven_and_old_vector_unchanged():
    result = IEComplexityAnalyzer(schema_mapper=mapper()).analyze(sample(), mode="observable")
    assert result.primary_metrics == {"C_A": None, "C_S": 0}
    assert set(result.all_metrics) == {"C_A", "C_S", *LEGACY_METRICS}
    assert result.metrics.to_dict() == result.all_metrics
    assert result.audit["C_A"]["reason"] == "candidate_set_not_observable"


def test_schema_expression_mapping_does_not_invent_numeric_difficulty():
    result = IEComplexityAnalyzer(schema_mapper=mapper()).analyze(sample("Extract number of units."), mode="observable")
    assert result.primary_metrics["C_S"] is None
    assert result.all_metrics["C_S"] == 0  # Historic fixed-header measurement preserved.
    audit = result.audit["primary"]["C_S"]
    assert audit["reason"] == "missing_schema_expression_provenance"
    assert audit["surface_mentions"]["unit_count"]["input"][0]["canonical_field"] == "unit_count"


@pytest.mark.parametrize("expression,field", [("number of units", "unit_count"), ("total units", "unit_count"),
    ("apartment count", "unit_count"), ("posted speed", "speed_limit"),
    ("damage category", "damage_level"), ("medication", "drug")])
def test_many_expressions_have_unique_canonical_mapping(expression, field):
    assert mapper().resolve(expression) == field
    assert expression in mapper().get_expressions(field)


def test_unknown_and_colliding_expressions_never_choose_arbitrary_field():
    m = SchemaMapper({"a": {"expressions": ["shared"]}, "b": {"expressions": ["shared"]}})
    assert m.resolve("missing") is None
    assert m.inspect("missing")["status"] == "unknown"
    assert m.resolve("shared") is None
    assert m.candidates("shared") == ("a", "b")
    assert m.inspect("shared")["status"] == "ambiguous"


def test_existing_bag_layout_read_only_frozen_snapshot(tmp_path):
    bags = {"unit_count": {"pool_id": "bag_unit_count", "expressions": ["number of units"],
                           "counts": [10], "probs": [1], "total_occurrences": 10}}
    path = tmp_path / "bag_store.json"
    path.write_text(json.dumps(bags), encoding="utf8")
    before = path.read_bytes()
    m = SchemaMapper.from_bags(path)
    assert m.resolve(" NUMBER   OF UNITS ") == "unit_count"
    assert m.get_expressions("unknown") == ()
    assert path.read_bytes() == before
    live = SchemaMapper(bags)
    bags["unit_count"]["expressions"].clear()
    assert live.resolve("number of units") == "unit_count"


def test_existing_expression_pool_adapter():
    pool = ExpressionPool("unit_count", ["housing"], "integer", "p", [ExpressionCandidate("unit_count", "total units", "observed")])
    assert SchemaMapper.from_pools({"p": pool}).resolve("total units") == "unit_count"


def test_legacy_json_and_sidecar_roundtrip(tmp_path):
    old = {"complexity_version": "ie-complexity-v1", "sample_id": "old", "asset_type": "base",
           "metrics": {"C_E": .2, "C_D": .3, "C_A": .4, "C_M": .5, "C_Q": 2, "C_O": 3, "C_S": 4},
           "audit": {code: {"status": "available"} for code in ["C_E", "C_D", "C_A", "C_M", "C_Q", "C_O", "C_S"]}}
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps(old) + "\n", encoding="utf8")
    original = path.read_bytes()
    row, result = next(read_complexity_sidecar(path))
    assert row == old and result.all_metrics == old["metrics"]
    assert ComplexityResult.from_dict(result.to_dict()) == result
    assert result.primary_metrics == {"C_A": .4, "C_S": None}
    assert path.read_bytes() == original


def test_sidecar_keeps_full_metrics_and_adds_primary_summary(tmp_path):
    result = IEComplexityAnalyzer(schema_mapper=mapper()).analyze(sample(), mode="observable")
    manifest = write_sidecar(tmp_path / "run", [sidecar_row("1", "external", result)], inputs=[])
    assert set(manifest["primary_complexity_summary"]) == {"C_A", "C_S"}
    assert len(manifest["complexity_summary"]) == 7
    assert manifest["primary_complexity_summary"]["C_S"]["mean"] == 0


def test_no_mapper_does_not_relabel_old_schema_surprisal():
    result = IEComplexityAnalyzer().analyze(sample(), mode="observable")
    assert result.primary_metrics["C_S"] is None and result.all_metrics["C_S"] == 0
    assert result.audit["primary"]["C_S"]["reason"] == "missing_schema_expression_reference"
