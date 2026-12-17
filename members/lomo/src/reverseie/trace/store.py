import json
from pathlib import Path

from .core import STAGES, StageTrace

def load_full_trace(path, trace_id):
    order={stage:index for index,stage in enumerate(STAGES)};rows=[]
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            value=json.loads(line)
            if value.get("trace_id")==trace_id: rows.append(StageTrace.from_dict(value))
    return sorted(rows,key=lambda x:(order.get(x.stage,999),x.metadata.get("task_id","")))
