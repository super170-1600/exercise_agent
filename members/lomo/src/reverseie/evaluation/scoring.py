from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class PairTokenScores:
    positive: list[float]
    negative: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


class PairScorer(Protocol):
    def score_pair(self, instruction: str, input_text: str,
                   positive: str, negative: str) -> PairTokenScores:
        """Score both complete outputs under exactly the same model and prefix."""
        ...
