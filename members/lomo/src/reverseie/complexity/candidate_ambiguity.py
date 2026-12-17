from __future__ import annotations

import math
from dataclasses import asdict,dataclass
from typing import Any


@dataclass(frozen=True)
class CandidatePool:
    target_field_id: str
    gold_field_id: str
    field_ids: list[str]
    values: list[str]

    @property
    def competition_available(self) -> bool: return len(self.field_ids) >= 2


@dataclass(frozen=True)
class CandidateProbability:
    label: str
    field_id: str
    value: str
    is_gold: bool
    logprob: float
    probability: float


@dataclass(frozen=True)
class CandidateAmbiguityResult:
    available: bool
    candidate_ambiguity: float | None = None
    gold_probability: float | None = None
    gold_margin: float | None = None
    hard_negative_field_id: str | None = None
    hard_negative_value: str | None = None
    hard_negative_probability: float | None = None
    reason: str | None = None


def normalize_logprobs(logprobs: list[float], tau: float = 1.0) -> list[float]:
    if not logprobs or tau <= 0 or any(not math.isfinite(x) for x in logprobs): raise ValueError("INVALID_LOGPROBS")
    scaled=[x/tau for x in logprobs]; peak=max(scaled); weights=[math.exp(x-peak) for x in scaled]; total=sum(weights)
    return [x/total for x in weights]


def compute_candidate_ambiguity(pool: CandidatePool, logprobs: list[float], tau: float = 1.0) -> tuple[CandidateAmbiguityResult,list[CandidateProbability]]:
    if not pool.competition_available:
        return CandidateAmbiguityResult(False,reason="candidate_competition_unavailable"),[]
    if len(logprobs)!=len(pool.field_ids) or len(pool.values)!=len(pool.field_ids): raise ValueError("CANDIDATE_LOGPROB_SIZE_MISMATCH")
    probabilities=normalize_logprobs(logprobs,tau); gold_index=pool.field_ids.index(pool.gold_field_id)
    entropy=-sum(p*math.log(p) for p in probabilities if p>0)/math.log(len(probabilities))
    hard_index=max((i for i in range(len(probabilities)) if i!=gold_index),key=probabilities.__getitem__)
    scores=[CandidateProbability(chr(65+i),fid,pool.values[i],i==gold_index,logprobs[i],probabilities[i]) for i,fid in enumerate(pool.field_ids)]
    return CandidateAmbiguityResult(True,entropy,probabilities[gold_index],probabilities[gold_index]-probabilities[hard_index],pool.field_ids[hard_index],pool.values[hard_index],probabilities[hard_index]),scores


def normalize_label(token: str) -> str | None:
    stripped=token.strip()
    return stripped if len(stripped)==1 and stripped.isascii() and stripped.isalnum() else None


def is_valid_logprob(value) -> bool:
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>-9999.0


def label_logprobs(top_logprobs: list[dict], labels: list[str]) -> tuple[dict[str,float] | None,str | None]:
    found={}
    for item in top_logprobs:
        label=normalize_label(str(item.get("token","")))
        logprob=item.get("logprob")
        if label in labels and label not in found and is_valid_logprob(logprob): found[label]=float(logprob)
    missing=[x for x in labels if x not in found]
    return (None,"candidate_label_missing_from_top_logprobs") if missing else (found,None)


@dataclass(frozen=True)
class CandidateScore:
    value: str
    role: str
    token_count: int
    token_logprobs: list[float]
    sum_logprob: float
    mean_logprob: float


@dataclass(frozen=True)
class CandidateDifficultyProfile:
    candidate_count: int
    candidate_scores: list[CandidateScore]
    candidate_distribution: list[dict[str,Any]]
    gold_value: str | None
    gold_probability: float | None
    strongest_competitor: str | None
    strongest_competitor_probability: float | None
    gold_margin: float | None
    normalized_candidate_entropy: float | None
    gold_rank: int | None
    misleading: bool | None
    score_type: str
    probe_model: str | None
    status: str
    reason: str | None = None

    def to_dict(self) -> dict[str,Any]: return asdict(self)


def score_external_candidate_result(payload: dict[str,Any]) -> CandidateDifficultyProfile:
    """Compute Candidate Ambiguity V1 from externally produced token logprobs."""
    rows=payload.get("candidates")
    count=len(rows) if isinstance(rows,list) else 0
    base={"candidate_count":count,"candidate_scores":[],"candidate_distribution":[],"gold_value":None,"gold_probability":None,"strongest_competitor":None,"strongest_competitor_probability":None,"gold_margin":None,"normalized_candidate_entropy":None,"gold_rank":None,"misleading":None,"score_type":"mean_token_logprob_softmax","probe_model":payload.get("probe_model")}
    def result(status,reason): return CandidateDifficultyProfile(**base,status=status,reason=reason)
    if count<2:return result("unavailable","candidate_count_less_than_two")
    gold_rows=[row for row in rows if isinstance(row,dict) and row.get("role")=="gold"]
    if len(gold_rows)!=1:return result("invalid","missing_gold" if not gold_rows else "multiple_gold_candidates")
    if any(not isinstance(row,dict) or row.get("role") not in {"gold","competitor"} for row in rows):return result("invalid","invalid_candidate_role")
    if any(not isinstance(row.get("token_logprobs"),list) or not row["token_logprobs"] for row in rows):return result("incomplete","empty_or_missing_token_logprobs")
    if any(not isinstance(x,(int,float)) or isinstance(x,bool) or not math.isfinite(x) for row in rows for x in row["token_logprobs"]):return result("invalid","non_finite_token_logprob")
    scores=[]
    for row in rows:
        values=[float(x) for x in row["token_logprobs"]];total=sum(values)
        scores.append(CandidateScore(str(row.get("value","")),row["role"],len(values),values,total,total/len(values)))
    probabilities=normalize_logprobs([x.mean_logprob for x in scores]);gold_index=next(i for i,x in enumerate(scores) if x.role=="gold");wrong_indices=[i for i,x in enumerate(scores) if x.role!="gold"];hard=max(wrong_indices,key=probabilities.__getitem__)
    entropy=-sum(p*math.log(p) for p in probabilities if p>0)/math.log(count);order=sorted(range(count),key=probabilities.__getitem__,reverse=True);rank=order.index(gold_index)+1
    distribution=[{"value":score.value,"role":score.role,"candidate_score":score.mean_logprob,"probability":probabilities[i]} for i,score in enumerate(scores)]
    return CandidateDifficultyProfile(count,scores,distribution,scores[gold_index].value,probabilities[gold_index],scores[hard].value,probabilities[hard],probabilities[gold_index]-probabilities[hard],entropy,rank,probabilities[gold_index]<probabilities[hard],"mean_token_logprob_softmax",payload.get("probe_model"),"complete",None)
