import json
from copy import deepcopy
from pathlib import Path

import pytest

from reverseie.evaluation import CalibrationConfig, NegativeCalibrator, PairTokenScores
from reverseie.complexity.candidate_ambiguity import score_external_candidate_result

ROOT = Path(__file__).resolve().parents[2]


class StubScorer:
    def __init__(self, positive=None, negative=None):
        self.positive = [-0.2, -0.4] if positive is None else positive
        self.negative = [-0.4, -0.6] if negative is None else negative
        self.calls = []

    def score_pair(self, instruction, input_text, positive, negative):
        self.calls.append((instruction, input_text, positive, negative))
        return PairTokenScores(self.positive, self.negative, {"backend": "test_fixture"})


def config(normalization="mean"):
    return CalibrationConfig(normalization, 0.0, 0.2, 1.0)


def row():
    return {"instruction": "Extract name and age.", "input": "Alice is 31. Bob is 42.",
            "gold_output": {"name": "Alice", "age": 31},
            "output": {"name": "Alice", "age": 42},
            "error_type": "value_swap", "strategy": "value_swap",
            "difficulty": "hard", "negative_id": "example"}


def test_scores_margin_reuse_and_input_preservation():
    source = row()
    before = deepcopy(source)
    scorer = StubScorer()
    result = NegativeCalibrator(scorer, config()).calibrate(source)
    assert result["positive_score"] == pytest.approx(-0.3)
    assert result["negative_score"] == pytest.approx(-0.5)
    assert result["margin"] == pytest.approx(0.2)
    expected = score_external_candidate_result({"candidates": [
        {"role": "gold", "value": "", "token_logprobs": scorer.positive},
        {"role": "competitor", "value": "", "token_logprobs": scorer.negative}]})
    assert result["positive_score"] == expected.candidate_scores[0].mean_logprob
    assert result["calibration"]["positive"]["sum_logprob"] == pytest.approx(-0.6)
    assert result["calibration"]["negative"]["token_count"] == 2
    assert source == before
    assert result["gold_output"] == before["gold_output"]
    assert result["negative_output"] == before["output"]
    assert scorer.calls == [(source["instruction"], source["input"],
                             '{"age": 31, "name": "Alice"}', '{"age": 42, "name": "Alice"}')]


@pytest.mark.parametrize("margin,expected", [
    (-2, "adversarial"), (-0.0001, "adversarial"), (0, "hard"),
    (0.2, "hard"), (0.2001, "medium"), (1, "medium"), (1.001, "easy")])
def test_threshold_boundaries(margin, expected):
    assert config().classify(margin) == expected


def test_length_normalization_and_sum_option():
    scorer = StubScorer([-1] * 4, [-1] * 8)
    mean = NegativeCalibrator(scorer, config()).calibrate(row())
    total = NegativeCalibrator(scorer, config("sum")).calibrate(row())
    assert mean["positive_score"] == mean["negative_score"] == -1
    assert mean["margin"] == 0 and mean["difficulty"] == "hard"
    assert total["positive_score"] == -4 and total["negative_score"] == -8
    assert total["margin"] == 4 and total["difficulty"] == "easy"


def test_negative_higher_probability_is_adversarial():
    result = NegativeCalibrator(StubScorer([-3], [-1]), config()).calibrate(row())
    assert result["margin"] == -2
    assert result["difficulty"] == "adversarial"


@pytest.mark.parametrize("values", [[], [float("nan")], [float("inf")], [True], [0.1]])
def test_bad_logprobs_are_not_classified(values):
    with pytest.raises(ValueError, match="logprob"):
        NegativeCalibrator(StubScorer(negative=values), config()).calibrate(row())


def test_alias_markdown_and_conflicting_outputs():
    source = row()
    source["gold_output"] = "| age |\n| --- |\n| 31 |"
    source["negative_output"] = "| age |\n| --- |\n| 42 |"
    del source["output"]
    scorer = StubScorer()
    NegativeCalibrator(scorer, config()).calibrate(source)
    assert scorer.calls[0][2:] == (source["gold_output"], source["negative_output"])
    source["output"] = "different"
    with pytest.raises(ValueError, match="Conflicting"):
        NegativeCalibrator(scorer, config()).calibrate(source)


def test_invalid_config_and_unchanged_negative():
    assert CalibrationConfig.load(ROOT / "configs/negative_calibration.yaml") == config()
    for values in [("other", 0, 0.2, 1), ("mean", 0, 2, 1), ("mean", 0, float("nan"), 1)]:
        with pytest.raises(ValueError):
            CalibrationConfig(*values)
    source = row()
    source["output"] = source["gold_output"]
    with pytest.raises(ValueError, match="equals Gold"):
        NegativeCalibrator(StubScorer(), config()).calibrate(source)
