from __future__ import annotations

import json
from types import SimpleNamespace

SYSTEM="""Generate strictly equivalent information-extraction request expressions. Do not generate merely related concepts. Return strict JSON only. Respect per-field limits: at most 5 aliases, 8 phrases, and 8 descriptions."""

class LLMExpressionExpander:
    def __init__(self,llm): self.llm=llm
    def expand(self,field_specs,seeds,trace_id="expression_pool_v1_expansion"):
        payload={"task":"Expand observed expressions with semantically exact IE request alternatives.","fields":field_specs,"observed_expressions":seeds,"levels":{"ALIAS":5,"PHRASE":8,"DESCRIPTION":8},"required_output":{"fields":[{"field":"canonical field","candidates":[{"expression":"text","expression_level":"alias|phrase|description"}]}]}}
        self.llm.set_trace_context(trace_id,None,"EXPRESSION_POOL_EXPANSION",["EXPRESSION_POOL_V1"])
        completion=self.llm.complete(SYSTEM,json.dumps(payload,ensure_ascii=False))
        return self.parse(completion.content),completion

    @staticmethod
    def parse(content):
        data=json.loads(content) if isinstance(content,str) else content
        if isinstance(data,list): data={"fields":data}
        if not isinstance(data,dict) or set(data)!={"fields"} or not isinstance(data["fields"],list):
            raise RuntimeError("EXPRESSION_EXPANSION_SCHEMA_INVALID")
        for row in data["fields"]:
            if not isinstance(row,dict) or set(row)!={"field","candidates"} or not isinstance(row["field"],str) or not isinstance(row["candidates"],list):
                raise RuntimeError("EXPRESSION_EXPANSION_SCHEMA_INVALID")
            for item in row["candidates"]:
                if not isinstance(item,dict) or set(item)!={"expression","expression_level"} or not isinstance(item["expression"],str) or item["expression_level"] not in {"alias","phrase","description"}:
                    raise RuntimeError("EXPRESSION_EXPANSION_SCHEMA_INVALID")
        return data

    @classmethod
    def from_audit(cls,path):
        audit=json.loads(path.read_text(encoding="utf-8"))
        return cls.parse(audit["content"]),SimpleNamespace(request_id=audit.get("request_id") or audit.get("request_hash"))
