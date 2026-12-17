from __future__ import annotations

import hashlib,json,os,urllib.request,urllib.error,uuid
from datetime import datetime,timezone
from pathlib import Path

from reverseie.complexity.candidate_ambiguity import label_logprobs


class DeepSeekCandidateProbe:
    def __init__(self,config): self.config=config; self.calls=0
    def probe(self,system,user,labels):
        last=None
        for attempt in (1,2):
            suffix="" if attempt==1 else "\nThe first output token MUST be exactly one of: "+", ".join(labels)+"."
            last=self._call(system,user+suffix,attempt)
            mapping,reason=label_logprobs(last["top_logprobs"],labels)
            if mapping is not None: return {**last,"label_logprobs":mapping,"probability_available":True,"reason":None,"constrained_retry_used":attempt==2}
        return {**last,"label_logprobs":None,"probability_available":False,"reason":reason,"constrained_retry_used":True}
    def _call(self,system,user,attempt):
        if self.calls>=int(self.config.get("max_calls",999)): raise RuntimeError("PROBE_CALL_BUDGET_EXCEEDED")
        key=os.getenv(self.config["api_key_env"])
        if not key: raise RuntimeError("PROVIDER_CREDENTIAL_NOT_LOADED")
        self.calls+=1; payload={"model":self.config["model"],"messages":[{"role":"system","content":system},{"role":"user","content":user}],"temperature":0,"max_tokens":int(self.config.get("max_tokens",2)),"logprobs":True,"top_logprobs":20,"stream":False}
        payload["enable_thinking"]=False
        body=json.dumps(payload,ensure_ascii=False).encode(); request_hash=hashlib.sha256(body).hexdigest(); req=urllib.request.Request(self.config["endpoint"].rstrip("/")+"/chat/completions",body,{"Content-Type":"application/json","Authorization":f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req,timeout=self.config.get("timeout_seconds",90)) as response: raw=response.read().decode()
            data=json.loads(raw); choice=data["choices"][0]; token_rows=((choice.get("logprobs") or {}).get("content") or [])
            if not token_rows: raise ValueError("MISSING_OUTPUT_LOGPROBS")
            first=token_rows[0]; result={"returned_token":first.get("token"),"returned_logprob":first.get("logprob"),"top_logprobs":first.get("top_logprobs") or [],"usage":data.get("usage") or {},"model":data.get("model"),"request_id":data.get("id"),"attempt":attempt}
            error=None
        except Exception as exc:
            raw=locals().get("raw",""); data={}; result=None; error=f"{type(exc).__name__}:{exc}"
        audit={"call_index":self.calls,"attempt":attempt,"request_hash":request_hash,"request_id":(data or {}).get("id"),"model":(data or {}).get("model",self.config["model"]),"received_at":datetime.now(timezone.utc).isoformat(),"system_prompt":system,"user_prompt":user,"request_payload":payload,"response":result,"token_usage":(data or {}).get("usage") or {},"status":"ERROR" if error else "SUCCESS","error":error,"raw_response":raw}
        directory=Path(self.config["audit_dir"]);directory.mkdir(parents=True,exist_ok=True);path=directory/f"probe_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}_{uuid.uuid4().hex}.json";path.write_text(json.dumps(audit,ensure_ascii=False),encoding="utf-8")
        if error: raise RuntimeError("PROBABILITY_PROVIDER_ERROR:"+error)
        return result
