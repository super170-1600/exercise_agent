from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

RELATIONS={"EQUIVALENT","RELATED_BUT_NOT_EQUIVALENT","BROADER","NARROWER","DIFFERENT_ATTRIBUTE","DOMAIN_DEPENDENT","AMBIGUOUS"}
DECISIONS={"PASS","FAIL","UNCERTAIN"}

@dataclass
class SemanticJudgment:
    field: str
    expression: str
    decision: str
    semantic_relation: str
    reason: str

    def validate(self):
        if self.decision not in DECISIONS or self.semantic_relation not in RELATIONS: raise ValueError("SEMANTIC_JUDGE_SCHEMA_INVALID")
        if not all(isinstance(x,str) and x for x in (self.field,self.expression,self.reason)): raise ValueError("SEMANTIC_JUDGE_SCHEMA_INVALID")
        return self

@dataclass
class ExpressionCandidate:
    field: str
    expression: str
    source_type: str
    domain: str | None = None
    semantic_type: str | None = None
    corpus: str | None = None
    dataset_split: str | None = None
    benchmark_role: str = "UNKNOWN"
    eligible_for_training: bool = False
    eligibility_reason: str = "UNKNOWN_LINEAGE"
    sample_id: str | None = None
    instruction: str | None = None
    header: list[str] | None = None
    gold_excerpt: str | None = None
    confidence: str | None = None
    status: str = "CANDIDATE"
    generated_from: list[str] = field(default_factory=list)
    ancestor_expression_ids: list[str] = field(default_factory=list)
    ancestor_benchmark_roles: list[str] = field(default_factory=list)
    ancestor_dataset_splits: list[str] = field(default_factory=list)
    provider_call_id: str | None = None
    generation_stage: str | None = None
    expression_level: str | None = None
    semantic_judge: SemanticJudgment | None = None
    cluster_id: str | None = None
    expression_id: str | None = None
    sampling: dict[str, Any] = field(default_factory=lambda:{"probability":None,"weight":None})

    def to_dict(self):
        value=asdict(self)
        return value

@dataclass
class ExpressionPool:
    field: str
    domains: list[str]
    semantic_type: str
    pool_id: str
    expressions: list[ExpressionCandidate]

    def to_dict(self): return asdict(self)
