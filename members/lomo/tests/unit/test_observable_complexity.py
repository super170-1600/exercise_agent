from copy import deepcopy
from math import log2

import pytest

from reverseie.complexity import IEComplexityAnalyzer, ObservableSample, SchemaStatistics
from reverseie.complexity.observable_gold import parse_gold, atomic_values
from reverseie.complexity.observable_matching import value_matches, date_value
from reverseie.complexity.calibration import pearson, average_ranks, compare_results, calibration_summary
from reverseie.dataset.exporting.observable import observable_sample
from test_ie_complexity import pair


def task(text="Alice is 31. Paris is her city.", gold=None, header="fixed"):
    return ObservableSample(text, "Extract name, age and city.",
                            gold if gold is not None else {"name": "Alice", "age": 31, "city": "Paris"},
                            "people", header)


def analyze(sample, **kwargs):
    return IEComplexityAnalyzer(**kwargs).analyze(sample, mode="observable")


def test_observable_formulas_and_not_applicable():
    result = analyze(task())
    assert 0 < result.metrics.evidence_dispersion < 1
    assert result.metrics.evidence_distance > 0
    assert result.metrics.output_cardinality == 2
    assert result.metrics.schema_uncertainty == 0
    assert result.metrics.record_mixing is None
    assert result.audit["C_M"]["status"] == "not_applicable"
    for code in ("C_A", "C_Q"):
        assert result.audit[code]["reason"] == "candidate_set_not_observable"


class Poison:
    def __deepcopy__(self, memo):
        raise AssertionError("hidden metadata was copied")

    def __iter__(self):
        raise AssertionError("hidden provenance was read")


def test_hidden_metadata_never_read_even_if_malformed():
    p = pair()
    before = analyze(p)
    p.audit_metadata = Poison()
    p.gold_lineage = Poison()
    p.source_id = Poison()
    p.task_view_id = Poison()
    p.surface_schema = Poison()
    p.selected_canonical_fields = Poison()
    p.group_id = Poison()
    result = IEComplexityAnalyzer().analyze(p, provenance=Poison(), mode="observable")
    assert result == before


def test_envelope_and_external_allowlist_independence():
    row = pair().to_dict()
    row.update(asset_metadata=Poison(), audit_metadata=Poison(), gold_lineage=Poison(), source_id=Poison())
    visible = observable_sample(row)
    assert analyze(row) == analyze(visible)
    normalized = {"input": visible.input, "instruction": visible.instruction, "gold": visible.gold,
                  "domain": visible.domain, "header_mode": visible.header_mode, "target_selector": Poison()}
    assert analyze(normalized) == analyze(visible)


@pytest.mark.parametrize("text,value,span", [
    ("cost 1,200.00 dollars", 1200, (5, 13)),
    ("rate -2.50 today", -2.5, (5, 10)),
    ("size 1e3 units", 1000, (5, 8)),
    ("date January 2, 2020.", "2020-01-02", (5, 20)),
    ("date 2 Jan 2020.", "2020/01/02", (5, 15)),
    ("城市是北京。", "北京", (3, 5)),
    ("Measured 1.31, then stopped.", 1.31, (9, 13)),
    ("A 52-year-old person.", 52, (2, 4)),
])
def test_deterministic_numeric_date_exact_matching(text, value, span):
    matches = value_matches(text, value)
    assert len(matches) == 1
    assert (matches[0]["start"], matches[0]["end"]) == span


@pytest.mark.parametrize("text,value", [("Anna", "Ann"), ("312", 12), ("SKU12", 12),
                                         ("007", 7), ("7", "007"), ("2020-01-02", 2020)])
def test_no_partial_identifier_or_locale_guess(text, value):
    assert value_matches(text, value) == []
    assert date_value("01/02/2020") is None


@pytest.mark.parametrize("text,gold,reason", [
    ("Alice and Alice", {"name": "Alice"}, "gold_value_ambiguous"),
    ("Bob", {"name": "Alice"}, "gold_value_missing"),
    ("1,000 then 1000", {"number": 1000}, "gold_value_ambiguous"),
    ("2020-01-02 and January 2, 2020", {"day": "2020-01-02"}, "gold_value_ambiguous"),
])
def test_alignment_is_all_or_unavailable(text, gold, reason):
    result = analyze(task(text, gold))
    assert result.metrics.evidence_dispersion is result.metrics.evidence_distance is None
    assert result.audit["C_D"]["reason"] == reason
    assert result.metrics.output_cardinality == 1


def test_mixing_recovered_from_gold_row_order_only():
    gold = [{"x": "AAA", "y": "DDD"}, {"x": "BBB", "y": "EEE"}, {"x": "CCC", "y": "FFF"}]
    blocks = analyze(task("AAA DDD BBB EEE CCC FFF", gold))
    woven = analyze(task("AAA BBB CCC DDD EEE FFF", gold))
    assert blocks.metrics.record_mixing == pytest.approx(0)
    assert woven.metrics.record_mixing > blocks.metrics.record_mixing
    reordered = analyze(task("AAA BBB CCC DDD EEE FFF", list(reversed(gold))))
    assert reordered.metrics.record_mixing == pytest.approx(woven.metrics.record_mixing)
    duplicate = analyze(task("Alice in Paris", [{"name": "Alice", "city": "Paris"}] * 2))
    assert duplicate.audit["C_M"]["reason"] == "shared_evidence_between_gold_records"


def test_single_value_and_empty_gold_boundaries():
    result = analyze(task("Only Alice.", {"name": "Alice"}))
    assert result.metrics.evidence_dispersion == result.metrics.evidence_distance == 0
    empty = analyze(task("", []))
    assert empty.metrics.output_cardinality == 0
    assert empty.audit["C_M"]["status"] == "not_applicable"


@pytest.mark.parametrize("gold", [
    {"name": "Alice", "age": 31},
    '[{"age":31,"name":"Alice"}]',
    {"columns": ["name", "age"], "rows": [{"name": "Alice", "age": 31}]},
    {"columns": ["name", "age"], "rows": [["Alice", 31]]},
    "| name | age |\n| --- | --- |\n| Alice | 31 |",
])
def test_gold_format_independence(gold):
    result = analyze(task("Alice is 31.", gold))
    assert result.metrics.output_cardinality == log2(3)
    assert result.metrics.evidence_dispersion == 0
    assert result.metrics.evidence_distance == pytest.approx(7.5 / 12)


@pytest.mark.parametrize("gold,reason", [
    ('{"x":1,"x":2}', "duplicate_gold_field"),
    ({"columns": ["x", "x"], "rows": [[1, 2]]}, "invalid_gold_fields"),
    ([{"x": 1}, {"y": 2}], "inconsistent_gold_schema"),
    ({"x": [1, 2]}, "non_atomic_gold_value"),
    ("| x |\n| --- |\n| a | b |", "invalid_gold_row_width"),
])
def test_invalid_gold_not_silently_repaired(gold, reason):
    result = analyze(task(gold=gold))
    assert result.metrics.output_cardinality is None
    assert result.audit["C_O"]["reason"] == reason


def test_markdown_escape_and_nonempty_cells():
    gold = "| val | other |\n| --- | --- |\n| a\\|b | |"
    assert parse_gold(gold).rows[0] == {"val": "a|b", "other": ""}
    assert len(atomic_values(parse_gold({"zero": 0, "false": False, "blank": " ", "null": None}))) == 2


def test_grouping_decimal_newline_and_cross_group_evidence():
    result = analyze(task("Value 3.14.\nNext is Alice!", {"v": 3.14, "name": "Alice"}))
    assert result.metrics.evidence_dispersion == pytest.approx(1)
    cross = analyze(task("Alpha. Beta.", {"phrase": "Alpha. Beta"}))
    assert cross.audit["C_E"]["reason"] == "evidence_crosses_group_boundary"
    assert cross.metrics.evidence_distance == 0
    chinese = analyze(task("北京。上海。", {"a": "北京", "b": "上海"}))
    assert chinese.metrics.evidence_dispersion == pytest.approx(1)


def test_observable_stats_are_visible_frozen_and_dataset_agnostic(tmp_path):
    rows = [task(header="open")] * 3 + [task(gold={"name": "Alice"}, header="open")]
    stats = SchemaStatistics.build_observable(rows, source_dataset="ADELIE+ODIE+ReverseIE pooled", source_sha256="a" * 64)
    before = stats.to_dict()
    assert analyze(rows[0], schema_stats=stats).metrics.schema_uncertainty < analyze(rows[-1], schema_stats=stats).metrics.schema_uncertainty
    assert stats.measure("people", ["unseen"]).value > 0
    assert analyze(rows[0]).audit["C_S"]["reason"] == "missing_schema_reference"
    assert stats.to_dict() == before
    stats.save(tmp_path / "stats.json")
    assert SchemaStatistics.load(tmp_path / "stats.json").digest == stats.digest
    canonical = SchemaStatistics.build([pair()], source_dataset="oracle", source_sha256="b" * 64)
    assert analyze(rows[0], schema_stats=canonical).audit["C_S"]["reason"] == "incompatible_schema_reference_namespace"


def test_odie_projection_without_reverseie_ids():
    row = {"text": "Alice is 31.", "instruction": "Extract.", "table": "| name |\n| --- |\n| Alice |",
           "domain": "people", "category": "fixed header"}
    assert analyze(row).metrics.output_cardinality == 1


def test_correlation_ties_constants_and_coverage():
    assert average_ranks([1, 1, 3]) == [1.5, 1.5, 3]
    assert pearson([1, 2, 3], [2, 4, 6])[0] == pytest.approx(1)
    assert pearson([1, 2, 3], [3, 2, 1])[0] == pytest.approx(-1)
    assert pearson([1, 1], [2, 2]) == (None, "constant_series")
    assert pearson([1], [1]) == (None, "insufficient_paired_samples")
    obs, oracle = analyze(pair()), IEComplexityAnalyzer().analyze(pair())
    compared = compare_results("one", obs, oracle)
    assert compared["metrics"]["C_O"]["absolute_error"] == 0
    summary = calibration_summary([compared])["metrics"]
    assert summary["C_O"]["paired_coverage"] == 1
    assert summary["C_M"]["paired_count"] == 0


def test_mode_validation_and_provenance_default_unchanged():
    p = pair()
    analyzer = IEComplexityAnalyzer()
    assert analyzer.analyze(p) == analyzer.analyze(p, mode="provenance")
    with pytest.raises(ValueError, match="INVALID_COMPLEXITY_MODE"):
        analyzer.analyze(p, mode="guess")
