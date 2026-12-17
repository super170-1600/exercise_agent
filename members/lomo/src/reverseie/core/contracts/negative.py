"""Contracts for negative supervision outputs and their change records."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class NegativeChangeView:
    """Read-only access to the existing negative ``changes[]`` mapping."""

    _value: Mapping[str, Any]

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> NegativeChangeView:
        return cls(value)

    @property
    def field(self) -> str | None:
        return self._value.get("field")

    @property
    def before(self) -> Any:
        return self._value.get("before")

    @property
    def after(self) -> Any:
        return self._value.get("after")

    @property
    def fusion_id(self) -> str | None:
        return self._value.get("fusion_id")

    @property
    def context_row_index(self) -> int | None:
        return self._value.get("context_row_index")

    @property
    def row_index(self) -> int | None:
        return self._value.get("row_index")

    @property
    def reason(self) -> str:
        return self._value["reason"]


@dataclass(frozen=True)
class CompetitionNegativeProvenance:
    negative_type: str
    target_record_id: str
    competition_record_id: str
    corrupted_fields: tuple[str, ...]
    gold_values: dict[str, Any]
    replacement_values: dict[str, Any]
    source: str = "competition_record"

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["corrupted_fields"] = list(self.corrupted_fields)
        return value


@dataclass(frozen=True)
class CompetitionNegativeValidation:
    negative_difference: bool
    competition_grounding: bool
    target_corruption: bool
    schema_compatibility: bool

    @property
    def valid(self) -> bool:
        return all(asdict(self).values())

    def to_dict(self) -> dict[str, bool]:
        return {**asdict(self), "valid": self.valid}


@dataclass(frozen=True)
class NegativeSample:
    instruction: str
    input: str
    output: Any
    gold_output: Any
    error_type: str
    strategy: str
    difficulty: str
    generation_reason: str
    changes: list[dict[str, Any]]
    source_id: str
    positive_pair_id: str
    negative_id: str
    serializer: str
    sample_type: str = "negative"
    difficulty_basis: str = "not_measured"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibratedNegativeSample(NegativeSample):
    """Negative supervision with optional model calibration measurements."""
    negative_output: Any = None
    positive_score: float | None = None
    negative_score: float | None = None
    margin: float | None = None
    generation_difficulty: str | None = None
    calibration: dict[str, Any] | None = None
