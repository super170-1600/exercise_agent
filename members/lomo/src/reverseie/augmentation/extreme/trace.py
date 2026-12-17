from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ExtremeCostFunnel:
    counts: Counter = field(default_factory=Counter)
    token_usage_by_role: dict[str, Counter] = field(default_factory=dict)

    def mark(self, stage: str, amount: int = 1) -> None:
        self.counts[stage] += amount

    def add_usage(self, role: str, usage: dict[str, Any]) -> None:
        bucket = self.token_usage_by_role.setdefault(role, Counter())
        for key in ("prompt_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"):
            bucket[key] += int(usage.get(key) or 0)

    def to_dict(self) -> dict[str, Any]:
        return {"counts": dict(self.counts), "token_usage_by_role": {role: dict(values) for role, values in self.token_usage_by_role.items()}}


@dataclass
class ExtremeTrace:
    source_id: str
    recipe: str
    stages: list[dict[str, Any]] = field(default_factory=list)

    def add(self, stage: str, status: str, **metadata: Any) -> None:
        self.stages.append({"stage": stage, "status": status, **metadata})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
