"""Persisted generation evidence reaches primary C_S, never the legacy vector."""
from copy import deepcopy
import json

import pytest

from reverseie.augmentation.registry_canonicalization import RegistryCanonicalizationController
from reverseie.complexity import IEComplexityAnalyzer, ObservableSample, SchemaStatistics
from reverseie.core import TaskPair
from reverseie.dataset.exporting.complexity import sidecar_row, write_sidecar, read_complexity_sidecar
from reverseie.dataset.exporting.schema_registry import encode_schema_registry_sample, decode_schema_registry_sample
from test_primary_schema_tiers import registry, case


def parent():
    return TaskPair("p", "g", "s", "affordable_housing", "en", "en",
        "The building contains 25 units.", "open_header", ["unit_count"],
        {"unit_count": "unit_count"}, "Extract all available information.",
        "direct_json_object", {"unit_count": 25}, [{"record_key": "r",
            "canonical_field": "unit_count", "surface_field": "unit_count", "value": 25,
            "evidence": "25 units"}])


def test_generation_persistence_primary_and_legacy_sidecar(tmp_path):
    reg, base = registry(), parent()
    before = deepcopy(base)
    generated = RegistryCanonicalizationController(reg).generate(base, "unit_count", instruction_mode="open")
    path = tmp_path / "registry.jsonl"
    path.write_text("".join(json.dumps(encode_schema_registry_sample(r)) + "\n" for r in generated), encoding="utf8")
    rows = [decode_schema_registry_sample(json.loads(l)) for l in path.read_text(encoding="utf8").splitlines()]
    stats = SchemaStatistics.build([base], source_dataset="fixture", source_sha256="0" * 64)
    analyzer = IEComplexityAnalyzer(schema_registry=reg, schema_stats=stats)
    sidecars = []
    for row, expected in zip(rows, [1/3, 2/3, 1]):
        pair = deepcopy(base)
        pair.canonical_text, pair.instruction = row["text"], row["instruction"]
        pair.gold_lineage[0]["evidence"] = row["value_surface"]
        result = analyzer.analyze(pair, {"schema_expressions": row["schema_expression_provenance"]})
        old = IEComplexityAnalyzer(schema_stats=stats).analyze(pair)
        assert result.all_metrics == old.all_metrics
        assert result.audit["C_S"] == old.audit["C_S"]
        assert result.all_metrics["C_S"] > 0  # Nonzero legacy surprisal is not used as primary.
        assert result.primary_metrics["C_S"] == pytest.approx(expected)
        assert analyzer.analyze(pair, mode="observable").primary_metrics["C_S"] is None
        sidecars.append(sidecar_row(row["cs_level"], "base", result))
    manifest = write_sidecar(tmp_path / "measured", sidecars, inputs=[])
    assert manifest["primary_complexity_summary"]["C_S"]["mean"] == pytest.approx(2/3)
    assert len(list(read_complexity_sidecar(tmp_path / "measured/complexity_metrics.jsonl"))) == 3
    assert base == before


def test_explicit_high_conflicting_actual_tiers_remain_null():
    reg = registry()
    row = RegistryCanonicalizationController(reg).generate(parent(), "unit_count")[2]
    visible = ObservableSample(row["text"], row["instruction"], row["gold"], row["domain"], row["header_mode"])
    result = IEComplexityAnalyzer(schema_registry=reg).analyze_primary_schema(
        visible, expression_provenance=row["schema_expression_provenance"])
    assert result["reason"] == "schema_expression_ambiguous"


def test_changed_final_task_invalidates_persisted_provenance():
    reg, task, p = case(["high"])
    value = {"input": task.input + " Altered.", "instruction": task.instruction,
             "gold": task.gold, "domain": task.domain, "header_mode": task.header_mode}
    assert IEComplexityAnalyzer(schema_registry=reg).analyze_primary_schema(
        value, expression_provenance=p)["reason"] == "schema_expression_task_mismatch"
