"""Versioned, read-only IE measurement results (no aggregate difficulty score)."""
from dataclasses import asdict, dataclass
from typing import Any

VERSION = "ie-complexity-v1"
OBSERVABLE_VERSION = "ie-complexity-observable-v1"
PRIMARY_PROFILE = "candidate-schema-primary-v1"
PRIMARY_METRICS = ("C_A", "C_S")
LEGACY_METRICS = ("C_E", "C_D", "C_M", "C_Q", "C_O")
METRIC_NAMES = dict(zip(
    ("C_E", "C_D", "C_A", "C_M", "C_Q", "C_O", "C_S"),
    ("evidence_dispersion", "evidence_distance", "candidate_ambiguity",
     "record_mixing", "target_selection", "output_cardinality", "schema_uncertainty"),
))


@dataclass(frozen=True)
class ObservableSample:
    """Only final task contents; no generation identities or hidden field maps."""
    input: str
    instruction: str
    gold: Any
    domain: str
    header_mode: str


@dataclass(frozen=True)
class ComplexityVector:
    evidence_dispersion: float | None
    evidence_distance: float | None
    candidate_ambiguity: float | None
    record_mixing: float | None
    target_selection: float | None
    output_cardinality: float | None
    schema_uncertainty: float | None

    def to_dict(self) -> dict[str, float | None]:
        return {code: getattr(self, name) for code, name in METRIC_NAMES.items()}


@dataclass(frozen=True)
class MetricResult:
    value: float | None
    audit: dict[str, Any]


def unavailable(reason: str, **details: Any) -> MetricResult:
    return MetricResult(None, {"status": "unavailable", "reason": reason, **details})


@dataclass(frozen=True)
class ComplexityResult:
    version: str
    metrics: ComplexityVector
    audit: dict[str, Any]

    @property
    def primary_metrics(self) -> dict[str, float | None]:
        # Legacy C_S is schema-set surprisal, not expression canonicalization.
        schema = self.audit.get("primary", {}).get("C_S", {})
        return {"C_A": self.metrics.candidate_ambiguity, "C_S": schema.get("value")}

    @property
    def all_metrics(self) -> dict[str, float | None]:
        """Unchanged seven-dimensional values, including legacy C_S semantics."""
        return self.metrics.to_dict()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ComplexityResult":
        """Read historic result JSON or seven-metric sidecar without reinterpretation."""
        from copy import deepcopy
        version = value.get("version", value.get("complexity_version"))
        if version not in {VERSION, OBSERVABLE_VERSION} or set(value.get("metrics", {})) != set(METRIC_NAMES):
            raise ValueError("INVALID_COMPLEXITY_RESULT")
        return cls(version, ComplexityVector(*(value["metrics"][code] for code in METRIC_NAMES)),
                   deepcopy(value.get("audit", {})))

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "metrics": self.metrics.to_dict(),
                "audit": asdict(self)["audit"]}
