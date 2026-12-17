from copy import deepcopy
from hashlib import sha256
import json
from math import log2

import pytest

from reverseie.complexity import IEComplexityAnalyzer, SchemaStatistics
from reverseie.complexity import measurement_metrics as m
from reverseie.dataset.exporting.complexity import sidecar_row, summarize, write_sidecar
from reverseie.core import TaskPair


def pair():
    return TaskPair("p", "g", "s", "people", "en", "en", "Alice is 31 in Paris.",
                    "fixed_header", ["name", "age"], {"name": "name", "age": "age"},
                    "Extract name and age.", "direct_json_object", {"name": "Alice", "age": 31},
                    [{"record_key": "r", "canonical_field": "name", "surface_field": "name", "value": "Alice", "evidence": "Alice"},
                     {"record_key": "r", "canonical_field": "age", "surface_field": "age", "value": 31, "evidence": "31"}])


@pytest.mark.parametrize("distractors,expected", [([], 0),
    ([{"name": "Bob", "city": "Rome"}, {"name": "Carol", "city": "Lyon"}], 0),
    ([{"name": "Alice", "city": "Paris"}] * 2, 1)])
def test_ambiguity_boundaries(distractors, expected):
    target = {"name": "Alice", "city": "Paris"}
    assert m.candidate_ambiguity({"r": target}, distractors, {"r": target}).value == pytest.approx(expected)


def test_ambiguity_partial_and_multi_target_mean():
    targets = {"a": {"name": "Alice", "city": "Paris"}, "b": {"name": "Bob", "city": "Lyon"}}
    distractors = [{"name": "Alice", "city": "Rome"}]
    first = m.candidate_ambiguity({"a": targets["a"]}, distractors, {"a": targets["a"]})
    assert 0 < first.value < 1
    result = m.candidate_ambiguity(targets, distractors, targets)
    assert result.value == pytest.approx(first.value / 2)
    assert result.audit["candidate_scores"] == [[1, .5], [1, 0]]
    assert all(sum(p) == pytest.approx(1) for p in result.audit["candidate_distribution"])


def test_ambiguity_missing_selector_and_missing_values():
    assert m.candidate_ambiguity({"a": {"name": "A"}}, [], {}).audit["reason"] == "missing_target_selector"
    assert m.candidate_ambiguity({"a": {"name": "A"}}, [{}], {"a": {"name": "A"}}).value is None
    assert m.candidate_ambiguity({"a": {"name": "A"}}, [], {"a": {"name": "B"}}).value is None


@pytest.mark.parametrize("n,k,expected", [(1, 1, 0), (4, 1, 2), (4, 2, log2(6)), (4, 4, 0)])
def test_selection(n, k, expected):
    result = m.target_selection(n, k)
    assert result.value == pytest.approx(expected)
    assert result.audit["selection_space"] == round(2 ** expected)


@pytest.mark.parametrize("n,k", [(0, 0), (1, 2), (4, -1), (4, 0), (True, 1), (4.0, 1)])
def test_invalid_selection(n, k):
    assert m.target_selection(n, k).value is None


def test_mixing_blocks_and_interleaving():
    spans = [(i * 10 + 1, i * 10 + 3) for i in range(9)]
    assert m.record_mixing(list("AAABBBCCC"), spans, 90).value == pytest.approx(0)
    assert m.record_mixing(list("ABCABCABC"), spans, 90).value == pytest.approx(1)
    assert m.record_mixing(list("AAA"), spans[:3], 90).value == 0
    assert m.record_mixing(None, None, 90).value is None


def test_evidence_dispersion_and_distance():
    assert m.evidence_dispersion(["a"], 1).value == 0
    assert m.evidence_dispersion(["a"] * 3, 3).value == 0
    assert m.evidence_dispersion(list("abc"), 3).value == pytest.approx(1)
    assert m.evidence_dispersion(None, 3).value is None
    assert m.evidence_distance([(1, 2)], 100).value == 0
    close = m.evidence_distance([(1, 2), (3, 4)], 100).value
    far = m.evidence_distance([(1, 2), (97, 98)], 100).value
    assert far == pytest.approx(.96) and far > close
    assert m.evidence_distance([(1, 102)], 100).value is None


def test_output_nonempty_and_duplicate_facts():
    facts = [{"record_key": "r", "canonical_field": str(i), "value": v}
             for i, v in enumerate([0, False, "x", None, "", "  ", []])]
    assert m.output_cardinality(facts).value == 2
    assert m.output_cardinality(facts + [facts[0]]).value is None


@pytest.mark.parametrize("serializer,answer", [("direct_json_object", {"age": 31, "name": "Alice"}),
    ("json", '  {"age":31, "name":"Alice"}  '), ("markdown_table", "| name | age |\n| Alice | 31 |")])
def test_output_serializer_independence(serializer, answer):
    p = pair()
    p.serializer, p.gold_answer = serializer, answer
    # Measurement trusts canonical lineage, does not parse formatter text.
    assert IEComplexityAnalyzer().analyze(p).metrics.output_cardinality == log2(3)


def reference():
    p = pair()
    rare = pair()
    rare.selected_canonical_fields = ["name"]
    rare.surface_schema = {"name": "name"}
    rare.gold_lineage = rare.gold_lineage[:1]
    return SchemaStatistics.build([p] * 4 + [rare], source_dataset="reference", source_sha256="0" * 64)


def test_schema_freeze_and_unknown(tmp_path):
    stats = reference()
    assert m.schema_uncertainty("fixed_header", "unknown", [], None).value == 0
    assert stats.measure("people", ["name", "age"]).value < stats.measure("people", ["name"]).value
    assert stats.measure("people", ["unseen"]).value == log2(8)
    assert stats.measure("people", ["age", "name"]).value == stats.measure("people", ["name", "age"]).value
    assert m.schema_uncertainty("open_header", "people", ["name"], None).value is None
    assert m.schema_uncertainty("open_header", "elsewhere", ["name"], stats).value is None
    path = tmp_path / "schema_stats.json"
    stats.save(path)
    assert SchemaStatistics.load(path).digest == stats.digest
    data = stats.domains
    data.clear()
    assert stats.domains
    with pytest.raises(FileExistsError):
        stats.save(path)
    bad = stats.to_dict()
    bad["alpha"] = 0
    with pytest.raises(ValueError):
        SchemaStatistics.from_dict(bad)


def test_analyzer_deterministic_missing_and_no_mutation():
    p = pair()
    before = deepcopy(p.to_dict())
    a = IEComplexityAnalyzer()
    result = a.analyze(p)
    assert result == a.analyze(p)
    assert p.to_dict() == before
    assert result.metrics.evidence_dispersion is None
    assert result.metrics.evidence_distance > 0
    assert result.metrics.record_mixing is None
    assert result.audit["C_A"]["reason"] == "missing_target_selector"
    assert result.metrics.target_selection is None


def test_source_identity_and_invalid_counts_are_not_corrected():
    p = pair()
    result = IEComplexityAnalyzer().analyze(p, {"source": {"source_id": "wrong", "records": []}})
    assert result.metrics.target_selection is None
    assert result.audit["input"]["record_error"] == "source_identity_mismatch"
    p.audit_metadata["fusion"] = {"target_records": {"wrong": {}}, "context_records": [], "selected_fields": ["age"]}
    assert IEComplexityAnalyzer().analyze(p).metrics.target_selection is None


def test_atomic_provenance_binding_groups_and_tampering():
    p = pair()
    source = {"source_id": "s", "records": [{"_record_key": "r", "name": "Alice", "age": 31}]}
    atomic = {"text_sha256": sha256(p.canonical_text.encode()).hexdigest(), "facts": [
        {**f, "start": p.canonical_text.index(f["evidence"]),
         "end": p.canonical_text.index(f["evidence"]) + len(f["evidence"]), "clause_id": "c"}
        for f in p.gold_lineage]}
    provenance = {"source": source, "atomic_evidence": atomic}
    result = IEComplexityAnalyzer().analyze(p, provenance)
    assert result.metrics.evidence_dispersion == result.metrics.record_mixing == result.metrics.target_selection == 0
    atomic["facts"][0]["start"] += 1
    bad = IEComplexityAnalyzer().analyze(p, provenance)
    assert bad.metrics.evidence_distance is None and bad.metrics.record_mixing is None
    assert bad.audit["C_D"]["reason"] == "invalid_atomic_fact_evidence"
    atomic["text_sha256"] = "wrong"
    assert IEComplexityAnalyzer().analyze(p, provenance).audit["C_M"]["reason"] == "evidence_text_hash_mismatch"


def test_repeated_evidence_is_not_guessed():
    p = pair()
    p.canonical_text += " Alice is also 31."
    assert IEComplexityAnalyzer().analyze(p).metrics.evidence_distance is None


def test_sidecar_and_summary(tmp_path):
    result = IEComplexityAnalyzer().analyze(pair())
    rows = [sidecar_row("p", "base", result)]
    summary = summarize(rows)
    assert summary["C_S"]["available_count"] == 1 and summary["C_S"]["std"] == 0
    assert summary["C_M"]["missing_reasons"] == {"missing_record_provenance": 1}
    root = tmp_path / "run"
    manifest = write_sidecar(root, rows, inputs=[])
    assert manifest["sidecar_sha256"] == sha256((root / "complexity_metrics.jsonl").read_bytes()).hexdigest()
    assert json.loads((root / "manifest.json").read_text())["complexity_summary"] == summary
    with pytest.raises(FileExistsError):
        write_sidecar(root, rows, inputs=[])


def test_invalid_schema_configuration_and_lineage():
    with pytest.raises(ValueError, match="INVALID_SCHEMA_REFERENCE_TYPE"):
        IEComplexityAnalyzer(schema_stats={})
    p = pair()
    p.header_type = "open_header"
    p.gold_lineage = p.gold_lineage[:1]
    result = IEComplexityAnalyzer(schema_stats=reference()).analyze(p)
    assert result.metrics.output_cardinality is None
    assert result.metrics.schema_uncertainty is None
    assert result.audit["C_O"]["reason"] == "invalid_gold_lineage_coverage"


def test_explicit_visible_selector_takes_priority_without_invented_fields():
    from reverseie.core.contracts.selection import SelectionSpec, SelectionConstraint
    from reverseie.task import TaskSpecification
    p = pair()
    spec = TaskSpecification.from_pair(p).to_dict()
    spec["target_selector"] = {"name": "Alice", "age": 31}
    p.audit_metadata["task_spec"] = spec
    p.audit_metadata["selection_spec"] = SelectionSpec((SelectionConstraint("name", "Alice"),),
                                                       policy="reduced_selector").to_dict()
    source = {"source_id": "s", "records": [
        {"_record_key": "r", "name": "Alice", "age": 31},
        {"_record_key": "other", "name": "Alice", "age": 42}]}
    result = IEComplexityAnalyzer().analyze(p, {"source": source})
    assert result.metrics.candidate_ambiguity == 1
    assert result.audit["C_A"]["selector_fields"] == ["name"]
    p.audit_metadata["selection_spec"] = SelectionSpec((SelectionConstraint("city", "Paris"),)).to_dict()
    assert IEComplexityAnalyzer().analyze(p, {"source": source}).audit["C_A"]["reason"] == "invalid_target_selector"


def test_unicode_character_offsets_not_bytes():
    p = pair()
    p.canonical_text = "中文 Alice is 31 in Paris."
    result = IEComplexityAnalyzer().analyze(p)
    assert result.audit["C_D"]["evidence_spans"][0] == [3, 8]


def test_open_header_analyzer_reference_is_frozen():
    p, stats = pair(), reference()
    p.header_type = "open_header"
    before = stats.to_dict()
    result = IEComplexityAnalyzer(schema_stats=stats).analyze(p)
    assert result.metrics.schema_uncertainty == stats.measure("people", ["name", "age"]).value
    assert stats.to_dict() == before
