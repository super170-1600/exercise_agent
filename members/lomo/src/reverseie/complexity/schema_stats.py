"""Frozen domain-conditioned schema frequencies, with one reserved unseen outcome."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import log2
from pathlib import Path
from typing import Iterable

from .contracts import MetricResult

SCHEMA_VERSION = "ie-schema-stats-v1"


def schema_key(fields: Iterable[str]) -> str:
    names = list(fields)
    if not names or any(not isinstance(x, str) or not x for x in names) or len(set(names)) != len(names):
        raise ValueError("INVALID_SCHEMA_FIELDS")
    return json.dumps(sorted(names), ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class SchemaStatistics:
    """Canonical JSON storage prevents mutation through caller-owned dictionaries."""
    _json: str

    @classmethod
    def from_dict(cls, value: dict) -> "SchemaStatistics":
        if (value.get("version") != SCHEMA_VERSION or value.get("alpha") != 1.0
                or value.get("unseen_policy") != "reserved_unknown_schema"
                or not isinstance(value.get("source_dataset"), str) or not value["source_dataset"]
                or not isinstance(value.get("source_sha256"), str)
                or len(value["source_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in value["source_sha256"])
                or not isinstance(value.get("domains"), dict) or not value["domains"]):
            raise ValueError("INVALID_SCHEMA_REFERENCE")
        for domain, data in value["domains"].items():
            if not isinstance(domain, str) or not domain or not isinstance(data, dict):
                raise ValueError("INVALID_SCHEMA_REFERENCE")
            counts = data.get("schema_counts")
            if (not isinstance(counts, dict) or not counts
                    or any(type(c) is not int or c <= 0 for c in counts.values())
                    or type(data.get("sample_count")) is not int
                    or data["sample_count"] != sum(counts.values())):
                raise ValueError("INVALID_SCHEMA_REFERENCE_COUNTS")
            for key in counts:
                if schema_key(json.loads(key)) != key:
                    raise ValueError("NONCANONICAL_SCHEMA_REFERENCE")
        return cls(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))

    @classmethod
    def build(cls, pairs: Iterable, *, source_dataset: str, source_sha256: str) -> "SchemaStatistics":
        from reverseie.task import TaskSpecification
        counts = defaultdict(Counter)
        for pair in pairs:
            spec = TaskSpecification.from_pair(pair)
            counts[pair.domain][schema_key(spec.target_fields)] += 1
        return cls.from_dict({"version": SCHEMA_VERSION, "source_dataset": source_dataset,
                              "source_sha256": source_sha256, "alpha": 1.0,
                              "unseen_policy": "reserved_unknown_schema",
                              "field_namespace": "canonical", "reference_policy": "all_header_types",
                              "domains": {d: {"sample_count": sum(c.values()), "schema_counts": dict(c)}
                                          for d, c in counts.items()}})

    @property
    def domains(self) -> dict:
        return self.to_dict()["domains"]

    @classmethod
    def build_observable(cls, samples: Iterable, *, source_dataset: str,
                         source_sha256: str) -> "SchemaStatistics":
        """Freeze one dataset or a caller-defined pooled corpus using visible Gold only."""
        from reverseie.dataset.exporting.observable import observable_sample
        from .observable_gold import parse_gold
        counts = defaultdict(Counter)
        for sample in samples:
            task = observable_sample(sample)
            fields = parse_gold(task.gold).fields
            counts[task.domain][schema_key(fields)] += 1
        return cls.from_dict({"version": SCHEMA_VERSION, "source_dataset": source_dataset,
                              "source_sha256": source_sha256, "alpha": 1.0,
                              "unseen_policy": "reserved_unknown_schema",
                              "field_namespace": "observable_gold", "reference_policy": "all_header_types",
                              "domains": {d: {"sample_count": sum(c.values()), "schema_counts": dict(c)}
                                          for d, c in counts.items()}})

    @property
    def digest(self) -> str:
        return sha256(self._json.encode("utf8")).hexdigest()

    def to_dict(self) -> dict:
        return json.loads(self._json)

    def save(self, path: str | Path) -> None:
        with Path(path).open("x", encoding="utf8", newline="\n") as stream:
            stream.write(self._json + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "SchemaStatistics":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8-sig")))

    def measure(self, domain: str, fields: Iterable[str]) -> MetricResult:
        key, data = schema_key(fields), self.domains[domain]
        count = data["schema_counts"].get(key, 0)
        # The frozen outcome space includes all observed schemas + one UNKNOWN.
        # Do not grow/re-estimate the reference vocabulary while scoring queries.
        vocabulary_size = len(data["schema_counts"]) + 1
        probability = (count + 1.0) / (data["sample_count"] + vocabulary_size)
        return MetricResult(-log2(probability), {
            "schema": json.loads(key), "domain": domain, "count": count,
            "sample_count": data["sample_count"], "vocabulary_size": vocabulary_size,
            "alpha": 1.0, "probability": probability, "unseen": count == 0,
            "unseen_policy": "reserved_unknown_schema", "reference_sha256": self.digest,
            "source_dataset": self.to_dict()["source_dataset"],
            "source_sha256": self.to_dict()["source_sha256"],
        })
