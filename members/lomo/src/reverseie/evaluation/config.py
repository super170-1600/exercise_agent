import math
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class CalibrationConfig:
    normalization: str
    adversarial_margin: float
    hard_margin: float
    medium_margin: float

    def __post_init__(self):
        if self.normalization not in ("mean", "sum"):
            raise ValueError("normalization must be mean or sum")
        values = (self.adversarial_margin, self.hard_margin, self.medium_margin)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError("Difficulty thresholds must be finite numbers")
        if not self.adversarial_margin <= self.hard_margin < self.medium_margin:
            raise ValueError("Require adversarial_margin <= hard_margin < medium_margin")

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("difficulty"), dict):
            raise ValueError("Config requires difficulty mapping")
        return cls(normalization=raw["scoring"]["normalization"], **raw["difficulty"])

    def classify(self, margin: float) -> str:
        if not math.isfinite(margin):
            raise ValueError("Margin must be finite")
        if margin < self.adversarial_margin:
            return "adversarial"
        if margin <= self.hard_margin:
            return "hard"
        if margin <= self.medium_margin:
            return "medium"
        return "easy"

    def to_dict(self) -> dict:
        return asdict(self)
