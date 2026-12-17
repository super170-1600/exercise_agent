from __future__ import annotations

import random


class AliasRegistry:
    def __init__(self, config: dict, seed: int): self.config=config; self.rng=random.Random(seed)
    def choose(self, domain: str, field: str, language: str) -> str:
        options=self.config.get(domain,{}).get(field,{}).get(language) or [field]
        return self.rng.choice(options)
