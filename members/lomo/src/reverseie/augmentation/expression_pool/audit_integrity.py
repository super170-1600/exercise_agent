import json
from pathlib import Path

def validate_provider_audit_integrity(audit_dir,candidates=(),judgments=()):
    errors=[];call_ids=set();provider_ids=set();files=list(Path(audit_dir).glob("call_*_attempt_*.json"))
    for path in files:
        row=json.loads(path.read_text(encoding="utf-8"));call_id=row.get("call_id") or row.get("request_id") or row.get("request_hash")
        if not call_id:errors.append(f"MISSING_CALL_ID:{path.name}")
        elif call_id in call_ids:errors.append(f"DUPLICATE_CALL_ID:{call_id}")
        call_ids.add(call_id)
        if row.get("request_id"):provider_ids.add(row["request_id"])
        if not row.get("system_prompt") or not row.get("user_prompt"):errors.append(f"MISSING_PROMPT:{path.name}")
        if row.get("status")=="SUCCESS" and not row.get("content"):errors.append(f"MISSING_RESPONSE:{path.name}")
    for x in candidates:
        if x.source_type=="llm_generated" and x.provider_call_id not in provider_ids:errors.append(f"CANDIDATE_CALL_NOT_FOUND:{x.expression}")
    judged={(x.field,x.expression.casefold().strip()) for x in judgments}
    candidate_keys={(x.field,x.expression.casefold().strip()) for x in candidates}
    for key in judged-candidate_keys:errors.append(f"JUDGE_RESULT_INPUT_NOT_FOUND:{key[0]}:{key[1]}")
    for x in candidates:
        if x.status=="ACCEPTED" and (x.field,x.expression.casefold().strip()) not in judged:errors.append(f"JUDGE_INPUT_NOT_FOUND:{x.expression}")
    if errors:raise ValueError("PROVIDER_AUDIT_INTEGRITY_FAILED:"+",".join(errors))
    return {"files":len(files),"call_ids":len(call_ids),"valid":True}
