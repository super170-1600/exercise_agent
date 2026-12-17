import json
import math
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

from reverseie.complexity.candidate_ambiguity import score_external_candidate_result
from reverseie.core import CanonicalSample
from reverseie.dataset.formatter.tulu import TuluFormatter

from .config import CalibrationConfig
from .scoring import PairScorer


class NegativeCalibrator:
    def __init__(self, scorer: PairScorer, config: CalibrationConfig):
        self.scorer = scorer
        self.config = config
        self.formatter = TuluFormatter(output_format="prompt_completion")

    def calibrate(self, row: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(row, dict):
            raise ValueError("Negative must be a JSON object")
        for key in ("input", "error_type", "strategy"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Missing or invalid {key}")
        instruction = row.get("instruction", "")
        if not isinstance(instruction, str):
            raise ValueError("instruction must be a string")
        if "gold_output" not in row or not ("negative_output" in row or "output" in row):
            raise ValueError("Require gold_output and output or negative_output")
        if "negative_output" in row and "output" in row and row["negative_output"] != row["output"]:
            raise ValueError("Conflicting output and negative_output")
        negative = row["negative_output"] if "negative_output" in row else row["output"]
        if negative == row["gold_output"]:
            raise ValueError("Negative output equals Gold")
        outputs = []
        for value in (row["gold_output"], negative):
            # Match the existing training formatter, including JSON key order/spacing.
            json.dumps(value, allow_nan=False)
            sample = CanonicalSample(id="", task="information_extraction",
                                     source_text=row["input"], instruction=instruction, target=value)
            completion = self.formatter.format(sample)["completion"]
            if not completion.strip():
                raise ValueError("Empty completion")
            outputs.append(completion)
        token_scores = self.scorer.score_pair(instruction, row["input"], *outputs)
        for values in (token_scores.positive, token_scores.negative):
            if not isinstance(values, list) or not values:
                raise ValueError("Missing answer token logprobs")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v > 0 for v in values):
                raise ValueError("Invalid answer token logprob")
        # Reuse the established aggregation; do not compute a new likelihood.
        profile = score_external_candidate_result({"candidates": [
            {"value": outputs[0], "role": "gold", "token_logprobs": token_scores.positive},
            {"value": outputs[1], "role": "competitor", "token_logprobs": token_scores.negative},
        ]})
        if profile.status != "complete":
            raise ValueError(f"Scoring failed: {profile.reason}")
        positive, wrong = profile.candidate_scores
        attribute = "mean_logprob" if self.config.normalization == "mean" else "sum_logprob"
        positive_score, negative_score = getattr(positive, attribute), getattr(wrong, attribute)
        margin = positive_score - negative_score
        if not all(math.isfinite(v) for v in (positive_score, negative_score, margin)):
            raise ValueError("Non-finite aggregated score")
        result = deepcopy(row)
        result.update(
            negative_output=deepcopy(negative),
            positive_score=positive_score, negative_score=negative_score, margin=margin,
            difficulty=self.config.classify(margin),
            generation_difficulty=row.get("generation_difficulty", row.get("difficulty")),
            difficulty_basis="model_likelihood_margin",
            calibration={
                "config": self.config.to_dict(),
                "score_type": attribute,
                "positive": asdict(positive), "negative": asdict(wrong),
                "scorer": deepcopy(token_scores.metadata),
            },
        )
        return result

    def calibrate_sample(self, sample):
        """Calibrate a formal negative without any storage-envelope knowledge."""
        from reverseie.core.contracts import NegativeSample, CalibratedNegativeSample
        if not isinstance(sample, NegativeSample):
            raise ValueError("CALIBRATION_NEGATIVE_REQUIRED")
        return CalibratedNegativeSample(**self.calibrate(sample.to_dict()))

    def calibrate_file(self, input_path: str | Path, output_dir: str | Path, *, overwrite=False) -> dict[str, Any]:
        from reverseie.dataset.exporting.calibration import calibrate_file
        return calibrate_file(self, input_path, output_dir, overwrite=overwrite)
