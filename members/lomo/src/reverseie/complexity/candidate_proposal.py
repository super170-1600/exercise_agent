from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class ProposalTarget:
    target_field_id: str
    competitor_field_ids: list[str]
    proposal_truncated: bool = False


PROPOSAL_SYSTEM = """You are identifying plausible competing answer values for an information extraction target.
A competitor is NOT just any value in the text. It should be a value an extraction model could plausibly confuse with the Gold because of semantic role, context, relation, state, temporal role, record binding, or similar value type.
Use ONLY provided existing field IDs. Never invent or modify a field or value. Never include the Gold field itself. Do not add clearly impossible values. Zero competitors is valid. Prefer precision. Judge competition in GENERATED TEXT context, not only field names. Return JSON only."""


def build_proposal_prompt(generated_text: str, facts: list[dict], targets: list[dict]) -> tuple[str,str]:
    payload={"generated_text":generated_text,"structured_facts":facts,"targets":targets,"output_contract":{target["target_field_id"]:[] for target in targets}}
    return PROPOSAL_SYSTEM,json.dumps(payload,ensure_ascii=False)


def parse_proposal(content: str, valid_field_ids: set[str], gold_by_target: dict[str,str], max_competitors: int = 4) -> list[ProposalTarget]:
    try:
        data=json.loads(content)
        rows=data["targets"] if "targets" in data else [{"target_field_id":key,"competitor_field_ids":value} for key,value in data.items()]
    except (json.JSONDecodeError,KeyError,TypeError) as exc: raise ValueError("PROPOSAL_INVALID_SCHEMA") from exc
    if not isinstance(rows,list) or {r.get("target_field_id") for r in rows}!=set(gold_by_target): raise ValueError("PROPOSAL_INVALID_TARGET_SET")
    result=[]
    for row in rows:
        target=row.get("target_field_id"); competitors=row.get("competitor_field_ids")
        if not isinstance(competitors,list) or len(set(competitors))!=len(competitors) or any(not isinstance(x,str) for x in competitors): raise ValueError("PROPOSAL_INVALID_SCHEMA")
        if target not in valid_field_ids or any(x not in valid_field_ids for x in competitors): raise ValueError("PROPOSAL_HALLUCINATED_FIELD_ID")
        if gold_by_target[target] in competitors or target in competitors: raise ValueError("PROPOSAL_GOLD_AS_COMPETITOR")
        result.append(ProposalTarget(target,competitors[:max_competitors],len(competitors)>max_competitors))
    return result
