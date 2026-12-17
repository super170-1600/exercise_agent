from __future__ import annotations

import json
import re
from pathlib import Path

from .models import ExpressionCandidate
from .data_policy import ExperimentDataPolicy

def _headers(table):
    line=next((x for x in table.splitlines() if x.strip().startswith("|")),"")
    return [x.strip() for x in line.strip().strip("|").split("|")]

def _norm(text): return re.sub(r"[^a-z0-9]+"," ",text.casefold()).strip()

class ObservedExpressionMiner:
    """High-precision mining from instruction + table header + gold, never header grep alone."""
    def __init__(self, field_specs, policy=None): self.field_specs={x["field"]:x for x in field_specs};self.policy=policy or ExperimentDataPolicy()

    def mine_files(self, files):
        output=[]
        for path,split in files:
            if self.policy.role_for_split(split)=="HELD_OUT_TEST": raise ValueError("TEST_SPLIT_FORBIDDEN_FOR_POOL_BUILDING")
            data=json.loads(Path(path).read_text(encoding="utf-8"))
            for index,row in enumerate(data): output.extend(self.mine_record(row,split,f"{Path(path).name}:{index}"))
        return output

    def mine_record(self,row,split,sample_id):
        instruction=row.get("instruction") or "";headers=_headers(row.get("table") or "");normalized_headers={_norm(x):x for x in headers}
        results=[]
        for field,spec in self.field_specs.items():
            matched=[alias for alias in spec["odie_headers"] if _norm(alias) in normalized_headers]
            if not matched: continue
            patterns=sorted(set(spec.get("instruction_expressions",[])+matched),key=len,reverse=True)
            for pattern in patterns:
                hit=re.search(r"\b"+re.escape(pattern).replace(r"\ ",r"\s+")+r"s?\b",instruction,re.I)
                if not hit: continue
                expression=hit.group(0).strip()
                candidate=ExpressionCandidate(field=field,expression=expression,source_type="observed",domain=row.get("domain"),semantic_type=spec["semantic_type"],corpus="InstructIE/On-Demand-IE",dataset_split=split,sample_id=sample_id,instruction=instruction,header=headers,gold_excerpt=(row.get("table") or "")[:500],confidence="HIGH_CONFIDENCE_OBSERVED",expression_level=None)
                results.append(self.policy.apply(candidate))
                break
        return results
