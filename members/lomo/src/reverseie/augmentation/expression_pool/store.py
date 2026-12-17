import json
from pathlib import Path

from .models import ExpressionCandidate, ExpressionPool, SemanticJudgment

def write_jsonl(path, rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(json.dumps(x.to_dict(),ensure_ascii=False,sort_keys=True)+"\n" for x in rows),encoding="utf-8")

def save_pools(path, pools):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({key:value.to_dict() for key,value in pools.items()},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def load_pools(path):
    data=json.loads(Path(path).read_text(encoding="utf-8"));data=data.get("pools",data);output={}
    for key,pool in data.items():
        expressions=[]
        for row in pool["expressions"]:
            if row.get("semantic_judge"): row["semantic_judge"]=SemanticJudgment(**row["semantic_judge"])
            expressions.append(ExpressionCandidate(**row))
        output[key]=ExpressionPool(pool["field"],pool["domains"],pool["semantic_type"],pool["pool_id"],expressions)
    return output

def load_clean_pools(path="data/generated/expression_pools/current/expression_pools.json"):
    raw=json.loads(Path(path).read_text(encoding="utf-8"));meta=raw.get("build_metadata",{})
    if meta.get("pool_version")!="v1-clean" or meta.get("held_out_test_used") is not False:
        raise ValueError("PROTOTYPE_CONTAMINATED_POOL_FORBIDDEN")
    return load_pools(path)
