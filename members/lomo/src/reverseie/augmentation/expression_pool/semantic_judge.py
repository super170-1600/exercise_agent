from __future__ import annotations

import json

from .models import SemanticJudgment

SYSTEM="""You are a strict semantic equivalence judge for information-extraction field expressions. Decide whether using the candidate as an extraction request asks for exactly the same attribute as the canonical field. Related is not equivalent. Boolean status fields must not pass as event/entity nouns. Return one strict JSON object with key judgments and no markdown."""

def parse_judgments(raw):
    value=json.loads(raw)
    if not isinstance(value,dict) or set(value)!={"judgments"} or not isinstance(value["judgments"],list): raise ValueError("SEMANTIC_JUDGE_SCHEMA_INVALID")
    return [SemanticJudgment(**row).validate() for row in value["judgments"]]

class SemanticEquivalenceJudge:
    def __init__(self,llm=None): self.llm=llm
    def judge(self,candidates,field_specs,trace_id="expression_pool_v1_judge"):
        if self.llm is None: raise RuntimeError("SEMANTIC_JUDGE_PROVIDER_REQUIRED")
        payload={"task":"Judge strict attribute equivalence for every candidate.","fields":field_specs,"candidates":[{"field":x.field,"expression":x.expression,"domain":x.domain,"source_type":x.source_type} for x in candidates],"relations":["EQUIVALENT","RELATED_BUT_NOT_EQUIVALENT","BROADER","NARROWER","DIFFERENT_ATTRIBUTE","DOMAIN_DEPENDENT","AMBIGUOUS"],"decisions":["PASS","FAIL","UNCERTAIN"],"required_output":{"judgments":[{"field":"string","expression":"string","decision":"PASS|FAIL|UNCERTAIN","semantic_relation":"allowed relation","reason":"string"}]}}
        self.llm.set_trace_context(trace_id,None,"EXPRESSION_POOL_SEMANTIC_JUDGE",["EXPRESSION_POOL_V1"])
        completion=self.llm.complete(SYSTEM,json.dumps(payload,ensure_ascii=False))
        return parse_judgments(completion.content)
