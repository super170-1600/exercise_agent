from __future__ import annotations
import hashlib, json
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

def stable_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()

@dataclass
class ValidatedBaseArtifact:
    source_id: str; domain: str; structured_source: list[dict[str, Any]]; canonical_text: str; instruction: str; gold: Any; task_view: str; header_mode: str; output_format: str; evidence: list[dict[str, Any]]
    genre: str = "report"
    provider_provenance: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, bool] = field(default_factory=lambda: {"fact_pass": True, "grounding_pass": True, "gold_contract_pass": True, "naturalness_pass": True})
    def require_validated(self) -> None:
        if not all(self.validation.get(k) is True for k in ("fact_pass", "grounding_pass", "gold_contract_pass", "naturalness_pass")):
            raise ValueError("VALIDATED_BASE_REQUIRED")

@dataclass(frozen=True)
class ExtremeDifficultyPlan:
    path: str; target_mode: str; operators: tuple[str, ...]

@dataclass
class DifficultyArtifact:
    base: ValidatedBaseArtifact; document: str; instruction: str; gold: Any; evidence: list[dict[str, Any]]; source_ids: list[str]
    operators_passed: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    @classmethod
    def from_base(cls, base: ValidatedBaseArtifact) -> "DifficultyArtifact":
        base.require_validated(); return cls(base, base.canonical_text, base.instruction, deepcopy(base.gold), deepcopy(base.evidence), [base.source_id], metadata={"genre": base.genre})
    def clone(self) -> "DifficultyArtifact": return deepcopy(self)
    def snapshot(self) -> dict[str, Any]: return asdict(self)
    @property
    def composition_depth(self) -> int: return len(self.operators_passed)
    @property
    def composite_hard(self) -> bool: return self.composition_depth >= 3
