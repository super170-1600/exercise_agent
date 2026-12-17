from __future__ import annotations
import hashlib,json
from pathlib import Path

from reverseie.core.exceptions import ConfigurationError

MODES={"off","lexical","lexical_description"}
class FEPSelector:
    def __init__(self,path,mode="off"):
        if mode not in MODES:raise ValueError("FEP_MODE_INVALID")
        self.mode=mode;self.path=Path(path);self.version=None;self.pools={}
        if mode!="off":
            if not self.path.is_file():
                raise ConfigurationError(f"FEP_POOL_FILE_MISSING:{self.path}")
            try:
                payload=json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ConfigurationError(f"FEP_POOL_FILE_INVALID_JSON:{self.path}") from exc
            self.version=payload.get("metadata",{}).get("version") or payload.get("metadata",{}).get("pool_version") or "FEP_V3";self.pools={x["field_id"]:x for x in payload["pools"]}
    @staticmethod
    def _pick(source_id,field_id,kind,candidates):
        eligible=[x for x in candidates if x.get("eligible_for_sampling") is True]
        if not eligible:return None
        digest=hashlib.sha256(f"{source_id}\0{field_id}\0{kind}".encode()).digest();return eligible[int.from_bytes(digest[:8],"big")%len(eligible)]
    def select(self,source):
        if self.mode=="off":return []
        output=[];fields={k for record in source.records for k in record if not k.startswith("_")}
        for field in sorted(fields):
            field_id=f"{source.domain}.{field}";pool=self.pools.get(field_id)
            if not pool:continue
            lexical=self._pick(source.source_id,field_id,"lexical",pool.get("lexical_bag",[]));description=self._pick(source.source_id,field_id,"description",pool.get("description_pool",[])) if self.mode=="lexical_description" else None
            if lexical:output.append({"field_id":field_id,"field_name":field,"field_concept":pool.get("field_concept",{}).get("en"),"pool_version":self.version,"selector":"SHA256_STABLE_MODULO","selected_mode":self.mode,"candidate_count":sum(x.get("eligible_for_sampling") is True for x in pool.get("lexical_bag",[])),"description_candidate_count":sum(x.get("eligible_for_sampling") is True for x in pool.get("description_pool",[])),"sampled_expression":lexical["expression"],"sampled_description":description["expression"] if description else None})
        return output
