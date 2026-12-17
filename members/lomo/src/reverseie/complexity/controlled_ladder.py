from __future__ import annotations

import math
from dataclasses import dataclass

from .candidate_ambiguity import is_valid_logprob,normalize_logprobs,normalize_label


def analyze_active_candidates(top_logprobs,candidates,gold_valid=True,gold_unique=True):
    by_label={c["label"]:c for c in candidates};ranked=[];seen={}
    for rank,item in enumerate(top_logprobs,1):
        token=str(item.get("token",""));label=normalize_label(token);logprob=item.get("logprob");candidate=by_label.get(label)
        mapped=candidate["candidate_id"] if candidate and is_valid_logprob(logprob) else None
        ranked.append({"rank":rank,"token":token,"logprob":logprob,"normalized_candidate_label":label if label in by_label else None,"maps_to_candidate_id":mapped})
        if candidate and is_valid_logprob(logprob) and label not in seen:seen[label]={"rank":rank,"logprob":float(logprob),"candidate":candidate}
    gold=next(c for c in candidates if c["is_gold"]);gold_item=seen.get(gold["label"]);active=[seen[c["label"]] for c in candidates if c["label"] in seen];wrong=[x for x in active if not x["candidate"]["is_gold"]]
    probabilities={};ambiguity=None;gold_probability=None;margin=None;strongest=None
    if active:
        probs=normalize_logprobs([x["logprob"] for x in active]);probabilities={x["candidate"]["candidate_id"]:p for x,p in zip(active,probs)}
        if len(active)>=2:ambiguity=-sum(p*math.log(p) for p in probs if p>0)/math.log(len(active))
        if gold_item:gold_probability=probabilities[gold["candidate_id"]]
        if gold_item and wrong:
            strongest=max(wrong,key=lambda x:probabilities[x["candidate"]["candidate_id"]]);margin=gold_probability-probabilities[strongest["candidate"]["candidate_id"]]
    gold_rank=gold_item["rank"] if gold_item else ">20";severe=not gold_item and gold_valid and gold_unique
    finite_non_candidate=[x for x in ranked if is_valid_logprob(x["logprob"]) and x["maps_to_candidate_id"] is None]
    top1=ranked[0] if ranked else None;top1_label=(top1 or {}).get("normalized_candidate_label")
    classification="SEVERE_MISLEADING" if severe else "MISLEADING" if isinstance(gold_rank,int) and gold_rank>1 else "COMPETITIVE" if gold_item and wrong else "EASY_NO_ACTIVE_COMPETITION"
    return {"top_logprobs":ranked,"active_candidate_ids":[x["candidate"]["candidate_id"] for x in active],"active_candidate_count":len(active),"active_competition":bool(wrong),"active_candidate_probabilities":probabilities,"active_ambiguity":ambiguity,"gold_in_top20":gold_item is not None,"gold_rank":gold_rank,"gold_logprob":gold_item["logprob"] if gold_item else None,"gold_probability_observed":gold_item is not None,"gold_active_probability":gold_probability,"gold_active_margin":margin,"margin_available":margin is not None,"margin_unavailable_reason":None if margin is not None else "no_active_non_gold_candidate" if gold_item else "gold_not_in_top20","strongest_active_competitor":strongest["candidate"]["candidate_id"] if strongest else None,"strongest_wrong_logprob":strongest["logprob"] if strongest else None,"top1_label":top1_label,"top1_is_gold":bool(top1_label and top1_label==gold["label"]),"format_token_interference":bool(finite_non_candidate),"format_tokens":finite_non_candidate,"severe_misleading":severe,"classification":classification,"exclude_from_difficulty_analysis":not gold_unique}
