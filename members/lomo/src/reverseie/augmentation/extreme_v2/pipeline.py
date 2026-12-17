from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable
from .gates import TaskContractGate, UniqueGoldGate, fact_grounding_gate
from .models import DifficultyArtifact, ExtremeDifficultyPlan, ValidatedBaseArtifact, stable_hash
from .operators import Operator

ALLOWED_PATHS = {"A": ("evidence_spread", "long_distance", "open_schema"), "B": ("evidence_spread", "candidate_distractor", "open_schema"), "C": ("multi_record_compose", "evidence_spread", "open_schema"), "D": ("multi_record_compose", "evidence_spread", "candidate_distractor", "open_schema"), "E": ("evidence_spread", "long_distance", "candidate_distractor", "open_schema")}

@dataclass
class OperatorTrace:
    operator: str; attempt: int; status: str; input_hash: str; output_hash: str; document_before: str; document_after: str; gold_before: Any; gold_after: Any; validator_results: dict[str, Any]; rollback_reason: str | None; provider: str | None; model: str | None

@dataclass
class V2Result:
    status: str; artifact: DifficultyArtifact; traces: list[OperatorTrace]; rejection_reason: str | None = None; naturalness_status: str = "NATURALNESS_NOT_RUN"

@dataclass
class CostFunnel:
    counts: Counter = field(default_factory=Counter); usage: dict[str, Counter] = field(default_factory=dict)
    def mark(self, name: str, amount: int=1) -> None: self.counts[name]+=amount
    def add_usage(self, role: str, usage: dict[str, Any]) -> None:
        bucket=self.usage.setdefault(role, Counter())
        for key in ("prompt_tokens","prompt_cache_hit_tokens","prompt_cache_miss_tokens","completion_tokens","reasoning_tokens","total_tokens"): bucket[key]+=int(usage.get(key) or 0)
    def to_dict(self) -> dict[str, Any]: return {"counts":dict(self.counts),"token_usage_by_role":{k:dict(v) for k,v in self.usage.items()}}

class ExtremeV2Pipeline:
    def __init__(self, operators: dict[str, Operator], *, max_operator_attempts: int=2, naturalness_judge: Callable[[DifficultyArtifact], bool]|None=None): self.operators=operators; self.max_operator_attempts=max_operator_attempts; self.naturalness_judge=naturalness_judge; self.funnel=CostFunnel()
    def run(self, base: ValidatedBaseArtifact, plan: ExtremeDifficultyPlan, kwargs_by_operator: dict[str, dict[str, Any]]|None=None) -> V2Result:
        base.require_validated()
        if plan.path not in ALLOWED_PATHS or plan.operators != ALLOWED_PATHS[plan.path]: raise ValueError("EXTREME_PATH_NOT_WHITELISTED")
        current=DifficultyArtifact.from_base(base); traces=[]; kwargs_by_operator=kwargs_by_operator or {}; self.funnel.mark("base_starts")
        for name in plan.operators:
            previous=current.clone(); failure=None
            for attempt in range(1,self.max_operator_attempts+1):
                grounding=None; unique=None; self.funnel.mark(f"operator.{name}.attempt")
                try:
                    candidate=self.operators[name].apply(previous.clone(), **kwargs_by_operator.get(name, {})); grounding=fact_grounding_gate(candidate); unique=UniqueGoldGate().validate(candidate); status="PASS" if grounding.passed and unique.passed else "FAIL"; failure=None if status=="PASS" else (grounding.reason if not grounding.passed else unique.reason)
                except (ValueError, TypeError, KeyError) as exc: candidate=previous.clone(); status="FAIL"; failure=str(exc)
                traces.append(OperatorTrace(name,attempt,status,stable_hash(previous.snapshot()),stable_hash(candidate.snapshot()),previous.document,candidate.document,previous.gold,candidate.gold,{"fact_grounding":bool(grounding and grounding.passed),"unique_gold":bool(unique and unique.passed)},failure,base.provider_provenance.get("provider"),base.provider_provenance.get("model")))
                if status=="PASS": current=candidate; self.funnel.mark(f"operator.{name}.pass"); break
                self.funnel.mark(f"operator.{name}.fail"); self.funnel.mark("rollbacks")
            else: return V2Result("REJECTED",previous,traces,failure,"NATURALNESS_NOT_RUN")
        unique=UniqueGoldGate().validate(current)
        if not unique.passed: return V2Result("REJECTED",current,traces,unique.reason,"NATURALNESS_NOT_RUN")
        contract=TaskContractGate().validate(current)
        if not contract.passed: return V2Result("REJECTED",current,traces,contract.reason,"NATURALNESS_NOT_RUN")
        if self.naturalness_judge is None: return V2Result("ACCEPTED",current,traces,None,"NATURALNESS_NOT_RUN")
        self.funnel.mark("naturalness_calls"); natural=bool(self.naturalness_judge(current))
        if not natural: self.funnel.mark("naturalness_rejects"); return V2Result("REJECTED",current,traces,"NATURALNESS_FAIL","FAIL")
        self.funnel.mark("final_accepted"); return V2Result("ACCEPTED",current,traces,None,"PASS")
