from __future__ import annotations

import random
import warnings
from collections import Counter, defaultdict

from reverseie.core import CanonicalSample
from .config import MixerConfig


class TaskMixer:
    def __init__(self, config: MixerConfig):
        self.config = config

    def mix(self, samples: list[CanonicalSample]) -> tuple[list[CanonicalSample], dict]:
        grouped: dict[str, list[CanonicalSample]] = defaultdict(list)
        for sample in samples:
            grouped[sample.task].append(sample)
        if self.config.mode == "count":
            requested = {task: int(value) for task, value in self.config.tasks.items()}
        else:
            weight_sum = sum(float(value) for value in self.config.tasks.values())
            if weight_sum <= 0:
                raise ValueError("Ratio weights must sum to more than zero")
            total = self.config.total if self.config.total is not None else len(samples)
            exact = {task: total * float(value) / weight_sum for task, value in self.config.tasks.items()}
            requested = {task: int(value) for task, value in exact.items()}
            remaining = total - sum(requested.values())
            order = sorted(exact, key=lambda task: (-(exact[task] - requested[task]), task))
            for task in order[:remaining]:
                requested[task] += 1
        rng = random.Random(self.config.seed)
        selected: list[CanonicalSample] = []
        shortages = {}
        for task, count in requested.items():
            available = grouped.get(task, [])
            take = min(count, len(available))
            if take < count:
                shortages[task] = {"requested": count, "available": len(available), "selected": take}
                warnings.warn(f"Task {task}: requested {count}, only {len(available)} available; no replacement sampling used", stacklevel=2)
            selected.extend(rng.sample(available, take))
        rng.shuffle(selected)
        stats = {"mode": self.config.mode, "seed": self.config.seed, "requested": requested, "available": {k: len(v) for k, v in grouped.items()}, "selected": dict(Counter(x.task for x in selected)), "shortages": shortages, "total": len(selected)}
        return selected, stats
