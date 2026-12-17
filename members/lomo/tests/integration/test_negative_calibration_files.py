import json
from copy import deepcopy

import pytest

from reverseie.evaluation import CalibrationConfig, NegativeCalibrator, PairTokenScores


class SequenceScorer:
    def __init__(self):
        self.index = 0

    def score_pair(self, instruction, input_text, positive, negative):
        margins = (2.0, 0.5, 0.1, -0.5)
        margin = margins[self.index]
        self.index += 1
        return PairTokenScores([-1.0], [-1.0 - margin], {"backend": "synthetic_test_only"})


def rows():
    return [{"input": "Alice 31, Bob 42", "instruction": "Extract age",
             "gold_output": {"age": 31}, "negative_output": {"age": 42},
             "error_type": "value_swap", "strategy": "value_swap",
             "difficulty": "hard", "negative_id": str(i)} for i in range(4)]


def test_file_report_all_difficulties_and_original_file_unchanged(tmp_path):
    path = tmp_path / "negative_pairs.jsonl"
    original = "".join(json.dumps(row) + "\n" for row in rows())
    path.write_text(original, encoding="utf-8")
    engine = NegativeCalibrator(SequenceScorer(), CalibrationConfig("mean", 0, 0.2, 1))
    report = engine.calibrate_file(path, tmp_path)
    assert path.read_text(encoding="utf-8") == original
    output = [json.loads(line) for line in (tmp_path / "negative_calibrated.jsonl").read_text().splitlines()]
    assert [r["difficulty"] for r in output] == ["easy", "medium", "hard", "adversarial"]
    assert [r["generation_difficulty"] for r in output] == ["hard"] * 4
    assert report["total_negatives"] == 4
    assert report["average_margin"] == pytest.approx(0.525)
    assert report["difficulty_distribution"] == dict.fromkeys(["easy", "medium", "hard", "adversarial"], 1)
    group = report["by_error_type"]["value_swap"]
    assert group["count"] == 4 and group["hard_ratio"] == 0.25 and group["adversarial_ratio"] == 0.25
    assert report["strategy_counts"]["value_swap"] == 4
    assert json.loads((tmp_path / "negative_calibration_report.json").read_text()) == report


def test_failure_keeps_prior_output_and_empty_input_report(tmp_path):
    path = tmp_path / "input.jsonl"
    output = tmp_path / "negative_calibrated.jsonl"
    output.write_text("prior output", encoding="utf-8")
    invalid = deepcopy(rows()[0])
    invalid.pop("gold_output")
    path.write_text(json.dumps(rows()[0]) + "\n" + json.dumps(invalid), encoding="utf-8")
    engine = NegativeCalibrator(SequenceScorer(), CalibrationConfig("mean", 0, 0.2, 1))
    with pytest.raises(ValueError, match=":2:"):
        engine.calibrate_file(path, tmp_path)
    assert output.read_text() == "prior output"
    assert not (tmp_path / "negative_calibration_report.json").exists()
    path.write_text("", encoding="utf-8")
    report = engine.calibrate_file(path, tmp_path)
    assert report["total_negatives"] == 0 and report["average_margin"] is None
    assert output.read_text() == ""
    with pytest.raises(ValueError, match="overwrite"):
        engine.calibrate_file(output, tmp_path)
