from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class GeneratedCandidate:
    candidate_id: str
    operator: str
    text: str
    generation_metadata: dict[str, Any] = field(default_factory=dict)
    fact_valid: bool = False
    fact_validation: dict[str, Any] = field(default_factory=dict)
    pattern_filter: dict[str, Any] = field(default_factory=dict)
    tsc: dict[str, Any] | None = None
    selected: bool = False
    reject_reasons: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)
