from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MixerConfig:
    mode: str
    tasks: dict[str, float | int]
    seed: int = 42
    total: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MixerConfig":
        cfg = cls(mode=data.get("mode", "ratio"), tasks=data.get("tasks", {}), seed=int(data.get("seed", 42)), total=data.get("total"))
        if cfg.mode not in {"ratio", "count"}:
            raise ValueError("Mixer mode must be 'ratio' or 'count'")
        if not cfg.tasks or any(float(value) < 0 for value in cfg.tasks.values()):
            raise ValueError("Mixer task weights/counts must be non-negative and non-empty")
        return cfg
