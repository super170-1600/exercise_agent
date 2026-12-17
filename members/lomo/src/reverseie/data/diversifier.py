from __future__ import annotations

import random
import string
import uuid
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from reverseie.core import SourceItem


class SourceDiversifier:
    """Creates independent, non-index-linear generation seeds."""

    def __init__(self, config: dict[str, Any], seed: int):
        self.config = config
        self.rng = random.Random(seed)

    def _identifier(self) -> str:
        styles = (
            lambda: str(self.rng.randint(100000, 99999999)),
            lambda: "".join(self.rng.choices(string.ascii_uppercase + string.digits, k=self.rng.randint(6, 12))),
            lambda: f"{''.join(self.rng.choices(string.ascii_uppercase, k=2))}-{self.rng.randint(1000,999999)}",
            lambda: str(uuid.UUID(int=self.rng.getrandbits(128))),
        )
        return self.rng.choice(styles)()

    def _value(self, field: str, spec: dict[str, Any], domain: dict[str, Any]) -> Any:
        kind = spec.get("type", "string")
        if kind == "id": return self._identifier()
        if kind == "person": return self.rng.choice(domain["entities"]["people"])
        if kind == "organization": return self.rng.choice(domain["entities"]["organizations"])
        if kind == "location": return self.rng.choice(domain["entities"].get("locations", ["Central District"]))
        if kind == "date": return (date.today() - timedelta(days=self.rng.randint(5, 1800))).isoformat()
        if kind == "time": return f"{self.rng.randint(7,20):02d}:{self.rng.choice((0,5,10,15,20,30,40,45,50,55)):02d}"
        if kind == "money": return f"{Decimal(str(self.rng.uniform(*spec.get('range',[25,50000])))).quantize(Decimal('0.01'))} {spec.get('currency','GBP')}"
        if kind == "integer": return self.rng.randint(*spec.get("range", [1, 100]))
        if kind == "number": return round(self.rng.uniform(*spec.get("range", [0, 100])), spec.get("digits", 1))
        if kind == "boolean": return bool(self.rng.getrandbits(1))
        if kind == "enum": return self.rng.choice(spec["values"])
        return f"{field} {self._identifier()}"

    def generate(self, count: int) -> list[SourceItem]:
        domains = self.config["domains"]
        output = []
        for index in range(count):
            domain_name = list(domains)[index % len(domains)]
            domain = domains[domain_name]
            language = "zh" if index % 2 == 0 else "en"
            record_count = 2 if self.rng.random() < self.config.get("multi_record_ratio", 0.3) else 1
            records = []
            for _ in range(record_count):
                record = {field: self._value(field, spec, domain) for field, spec in domain["fields"].items()}
                record["_record_key"] = self._identifier()
                records.append(record)
            output.append(SourceItem(f"src_{uuid.UUID(int=self.rng.getrandbits(128)).hex}", domain_name, language, records))
        return output
