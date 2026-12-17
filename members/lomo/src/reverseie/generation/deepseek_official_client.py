from __future__ import annotations

import hashlib,http.client,json,os,random,time,urllib.error,urllib.request,uuid
from dataclasses import dataclass
from datetime import datetime,timezone
from pathlib import Path
from typing import Any

from reverseie.core import ProviderBillingError, ProviderConfigurationError, ProviderError, ProviderTransientError
from reverseie.generation.llm_client import parse_usage
from reverseie.generation.providers import resolve_provider_config


@dataclass(frozen=True)
class OfficialCompletion:
    content: str
    usage: dict[str,Any]
    request_id: str|None
    model: str|None
    raw: dict[str,Any]


def build_chat_payload(model,messages,max_tokens,logprobs=False,top_logprobs=None,response_format=None):
    payload={"model":model,"messages":messages,"temperature":0,"max_tokens":max_tokens,"stream":False,"thinking":{"type":"disabled"}}
    if logprobs: payload.update(logprobs=True,top_logprobs=top_logprobs or 20)
    if response_format: payload["response_format"]=response_format
    return payload


def parse_chat_response(data):
    choice=data["choices"][0];message=choice["message"]
    return OfficialCompletion(message.get("content") or "",data.get("usage") or {},data.get("id"),data.get("model"),data)


def first_token_logprobs(data):
    rows=(((data.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or [])
    if not rows:return None
    return {"token":rows[0].get("token"),"logprob":rows[0].get("logprob"),"top_logprobs":rows[0].get("top_logprobs") or []}


class DeepSeekOfficialClient:
    def __init__(self,config):
        self.config=resolve_provider_config({**config,"provider":"deepseek_official"});self.calls=0;self._fatal_error=None
    def _key(self):
        key=os.getenv("DEEPSEEK_API_KEY")
        if not key:raise ProviderConfigurationError("DEEPSEEK_OFFICIAL_CREDENTIAL_NOT_LOADED")
        return key
    def complete(self,system,user):
        payload=build_chat_payload(self.config["model"],[{"role":"system","content":system},{"role":"user","content":user}],self.config.get("max_output_tokens",1024),response_format={"type":"json_object"})
        data=self._request("chat",payload,"/chat/completions",False,None)
        return parse_chat_response(data)
    def probe(self,system,user,labels):
        from reverseie.complexity.candidate_ambiguity import label_logprobs
        last=None
        for attempt in (1,2):
            suffix="" if attempt==1 else "\nThe first output token MUST be exactly one of: "+", ".join(labels)+"."
            payload=build_chat_payload(self.config["model"],[{"role":"system","content":system},{"role":"user","content":user+suffix}],self.config.get("max_tokens",4),True,20)
            data=self._request("chat",payload,"/chat/completions",True,20);first=first_token_logprobs(data)
            if first is None:last={"probability_available":False,"reason":"logprobs_missing","usage":data.get("usage") or {}};continue
            mapping,reason=label_logprobs(first["top_logprobs"],labels);last={**first,"usage":data.get("usage") or {},"model":data.get("model"),"request_id":data.get("id"),"label_logprobs":mapping,"probability_available":mapping is not None,"reason":reason,"constrained_retry_used":attempt==2}
            if mapping is not None:return last
        return last
    def diagnostic(self,payload):return self._request("chat",payload,"/chat/completions",True,20)
    def _request(self,endpoint_type,payload,path,logprobs_requested,top_requested):
        if self._fatal_error is not None:raise self._fatal_error
        max_calls=int(self.config.get("max_calls",999))
        if self.calls>=max_calls:raise ProviderError("DEEPSEEK_OFFICIAL_CALL_BUDGET_EXCEEDED")
        self.calls+=1;body=json.dumps(payload,ensure_ascii=False).encode();request_hash=hashlib.sha256(body).hexdigest();url=self.config.get("base_url","https://api.deepseek.com").rstrip("/")+path
        req=urllib.request.Request(url,body,{"Content-Type":"application/json","Authorization":"Bearer "+self._key()});data=None;raw="";status=None;error_type=None;error_message=None
        retries=int(self.config.get("provider_retry_count",3));backoff=float(self.config.get("provider_retry_backoff_seconds",1.0));provider_attempts=0
        for provider_attempts in range(1,retries+2):
            try:
                with urllib.request.urlopen(req,timeout=self.config.get("timeout_seconds",90)) as response:status=response.status;raw=response.read().decode()
                data=json.loads(raw);break
            except (urllib.error.URLError,TimeoutError,ConnectionError,http.client.HTTPException,json.JSONDecodeError) as exc:
                status=exc.code if isinstance(exc,urllib.error.HTTPError) else None
                if isinstance(exc,urllib.error.HTTPError):raw=exc.read().decode(errors="replace")
                error_type=type(exc).__name__;error_message=(raw or str(exc))[:2000]
                retryable=status is None or status==429 or (status is not None and 500<=status<600)
                if retryable and provider_attempts<=retries:
                    time.sleep(backoff*(2**(provider_attempts-1))+random.random()*0.25);continue
                break
        first=first_token_logprobs(data or {});usage=(data or {}).get("usage") or {};thinking_enabled=(payload.get("thinking") or {}).get("type")=="enabled";temperature=payload.get("temperature");top_p=payload.get("top_p");audit={"provider":"deepseek_official","endpoint_type":endpoint_type,"endpoint":url,"model":payload["model"],"status":"SUCCESS" if data else "ERROR","http_status":status,"request_id":(data or {}).get("id"),**parse_usage(usage),"logprobs_requested":logprobs_requested,"logprobs_available":first is not None,"top_logprobs_requested":top_requested,"returned_label":(first or {}).get("token"),"api_key_source":"DEEPSEEK_API_KEY","error_type":error_type,"error_message":error_message,"request_hash":request_hash,"provider_attempts":provider_attempts,"thinking":payload.get("thinking"),"reasoning_effort":payload.get("reasoning_effort"),"temperature_configured":temperature,"temperature_effective":"provider_ignored_in_thinking_mode" if thinking_enabled and temperature is not None else temperature,"top_p_configured":top_p,"top_p_effective":"provider_ignored_in_thinking_mode" if thinking_enabled and top_p is not None else top_p,"received_at":datetime.now(timezone.utc).isoformat()}
        directory=Path(self.config["audit_dir"]);directory.mkdir(parents=True,exist_ok=True);target=directory/f"official_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}_{uuid.uuid4().hex}.json";target.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
        if not data:
            if status==402:
                self._fatal_error=ProviderBillingError("PROVIDER_INSUFFICIENT_BALANCE");raise self._fatal_error
            if status in {400,401,422}:
                self._fatal_error=ProviderConfigurationError(f"PROVIDER_CONFIGURATION_ERROR:http_{status}");raise self._fatal_error
            raise ProviderTransientError(f"DEEPSEEK_OFFICIAL_API_ERROR:{status}:{error_type}")
        return data
