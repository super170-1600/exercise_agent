from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExtremeEvidence:
    canonical_field: str
    value: Any
    evidence: str
    record_key: str
    sentence_id: int
    paragraph_id: int = 0
    bound_record_key: str | None = None


@dataclass
class ExtremeCandidate:
    sample_id: str
    source_id: str
    domain: str
    recipe: str
    source_records: list[dict[str, Any]]
    base_text: str
    extreme_text: str
    instruction: str
    canonical_fields: list[str]
    gold_values: list[Any]
    evidence: list[ExtremeEvidence]
    difficulty_factors: set[str] = field(default_factory=set)
    distractors: list[dict[str, Any]] = field(default_factory=list)
    valid_competitor_count: int = 0
    naturalness_result: dict[str, Any] | None = None
    m0_result: dict[str, Any] | None = None
    provider_provenance: dict[str, Any] = field(default_factory=dict)
    training_pair: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["difficulty_factors"] = sorted(self.difficulty_factors)
        return value


@dataclass
class ExtremeDifficultyProfile:
    sample_id: str
    recipe: str
    open_schema: bool
    retrieve_oriented: bool
    target_field_count: int
    record_count: int
    evidence_sentence_count: int
    evidence_paragraph_count: int
    cross_sentence_binding_count: int
    max_evidence_sentence_distance: int
    mean_evidence_sentence_distance: float
    distractor_count: int
    valid_competitor_count: int
    has_temporal_revision: bool
    has_state_revision: bool
    has_measurement_revision: bool
    canonical_header_leak_count: int
    target_dispersion_score: float
    structural_difficulty: float
    schema_difficulty: float
    content_binding_difficulty: float
    fact_gate_pass: bool
    gold_grounding_pass: bool
    capability_gate_pass: bool
    naturalness_pass: bool
    m0_gold_rank: int | None = None
    m0_entropy: float | None = None
    m0_margin: float | None = None
    delta_entropy: float | None = None
    delta_margin: float | None = None
    final_status: str = "PENDING"
    rejection_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExtremeResult:
    candidate: ExtremeCandidate
    profile: ExtremeDifficultyProfile
    accepted: bool
    rejection_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {"candidate": self.candidate.to_dict(), "profile": self.profile.to_dict(), "accepted": self.accepted, "rejection_reasons": self.rejection_reasons}
