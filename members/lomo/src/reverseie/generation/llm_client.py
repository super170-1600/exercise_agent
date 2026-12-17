from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import random
import threading
import time
import uuid
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reverseie.core import (
    GenerationError,
    ProviderBillingError,
    ProviderConfigurationError,
    ProviderError,
    ProviderFatalError,
    ProviderTransientError,
)
from reverseie.generation.providers import resolve_provider_config
from reverseie.generation.call_store import CallStore, UsageAccounting, canonical_hash


@dataclass(frozen=True)
class LLMCompletion:
    content: str
    finish_reason: str | None
    reasoning_content: str
    usage: dict[str, Any]
    request_id: str | None
    model: str | None
    attempt: int
    max_output_tokens: int


def parse_usage(usage: dict[str, Any] | None) -> dict[str, Any]:
    usage = usage or {}
    details = usage.get("completion_tokens_details") or {}
    prompt_tokens = usage.get("prompt_tokens")
    cache_hit_tokens = usage.get("prompt_cache_hit_tokens")
    cache_miss_tokens = usage.get("prompt_cache_miss_tokens")
    return {
        "prompt_tokens": prompt_tokens,
        "prompt_cache_hit_tokens": cache_hit_tokens,
        "prompt_cache_miss_tokens": cache_miss_tokens,
        "prompt_cache_hit_rate": (
            cache_hit_tokens / prompt_tokens
            if isinstance(prompt_tokens, (int, float)) and prompt_tokens > 0
            and isinstance(cache_hit_tokens, (int, float))
            else None
        ),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }


class LLMClient:
    HEALTH_SYSTEM_PROMPT = "ReverseIE provider health check. Reply with OK."

    def __init__(self, config: dict[str, Any]):
        self.config = resolve_provider_config(config)
        self.config.setdefault("combined_fusion_judge", True)
        if self.config.get("cache_enabled", True):
            self.config.setdefault("cache_path", str(Path(self.config.get(
                "audit_dir", "outputs/current/intermediate/provider_calls")) / "llm_cache.sqlite3"))
        if self.config.get("mode", "live") != "mock":
            logging.getLogger("reverseie").info(
                "Provider: %s; Model: %s; Base URL: %s; Credential source: %s",
                self.config["provider"], self.config["model"],
                self.config["endpoint"], self.config["api_key_env"],
            )
        self.calls = 0
        self._lock = threading.Lock()
        self._local = threading.local()
        self._fatal_error: ProviderFatalError | None = None
        self.usage = UsageAccounting()
        cache_path = self.config.get("cache_path")
        self.call_store = CallStore(cache_path) if cache_path else None

    @contextmanager
    def candidate_scope(self, identity, dimensions):
        previous = getattr(self._local, "candidate", None)
        self._local.candidate = {"identity": identity, "dimensions": dimensions}
        try:
            yield
        finally:
            self._local.candidate = previous

    def count_usage(self, metric, value=1):
        scope = (getattr(self._local, "candidate", None) or {}).get("dimensions", {})
        self.usage.add(scope, metric, value)

    def request_identity(self, system, user):
        # Explicit inference settings only: never persist secrets, audit paths,
        # timeout/call budgets, or process-specific trace IDs in cache keys.
        keys = ("provider", "endpoint", "model", "temperature", "top_p", "seed", "stop",
                "thinking", "reasoning_effort", "response_format", "tools", "tool_choice",
                "max_output_tokens", "max_tokens", "max_output_tokens_by_role",
                "max_retry_output_tokens", "prompt_version")
        return canonical_hash({"version": 1, "system": system, "user": user,
            "config": {k: self.config[k] for k in keys if k in self.config},
            "token_limit": self._configured_max_output_tokens(system),
            "candidate": (getattr(self._local, "candidate", None) or {}).get("identity"),
            "source_id": self.trace_context.get("source_id")})

    def set_trace_context(self, trace_id=None, source_id=None, stage=None, logical_stages=None):
        self._local.trace_context={"trace_id":trace_id,"source_id":source_id,"stage":stage,"logical_stages":logical_stages or []}

    @property
    def trace_context(self) -> dict[str, Any]:
        return getattr(self._local, "trace_context", {})

    @staticmethod
    def _call_role(system_prompt: str, stage: str | None) -> str:
        if system_prompt == LLMClient.HEALTH_SYSTEM_PROMPT:
            return "provider_health"
        if system_prompt.startswith("Write one natural information-extraction instruction"):
            return "instruction_generation"
        if system_prompt.startswith("You are a strict natural-language quality reviewer"):
            return "naturalness_judge"
        if stage == "GENERATION_CALL":
            return "base_generation"
        return "other_judge"

    def _configured_max_output_tokens(self, system_prompt: str) -> int:
        role = self._call_role(system_prompt, self.trace_context.get("stage"))
        limits = self.config.get("max_output_tokens_by_role") or {}
        return int(limits.get(role, self.config.get("max_output_tokens", self.config.get("max_tokens", 1200))))

    def _reserve_call(self, max_calls: int) -> int:
        with self._lock:
            if self._fatal_error is not None:
                raise self._fatal_error
            if self.calls >= max_calls:
                raise ProviderError("PROVIDER_CALL_BUDGET_EXCEEDED")
            self.calls += 1
            return self.calls

    def record_parser_error(self, error_stage: str) -> None:
        audit_dir = Path(self.config.get("audit_dir", "outputs/current/intermediate/provider_calls"))
        target = getattr(self._local, "last_audit_path", None)
        if target is None or not Path(target).exists():
            return
        target = Path(target)
        record = json.loads(target.read_text(encoding="utf-8"))
        record["error_stage"] = error_stage
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)

    def _audit(self, attempt: int, request_hash: str, max_output_tokens: int, raw: str,
               response: dict[str, Any] | None, error_stage: str | None,
               retry_reason: str | None, system_prompt: str, user_prompt: str,
               started_at: str | None = None, latency_ms: float = 0.0,
               call_index: int | None = None, provider_attempts: int = 1,
               request_payload: dict[str, Any] | None = None) -> None:
        call_index = self.calls if call_index is None else call_index
        started_at = started_at or datetime.now(timezone.utc).isoformat()
        choice = ((response or {}).get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = (response or {}).get("usage") or {}
        parsed_usage = parse_usage(usage)
        request_payload = request_payload or {}
        request_thinking = request_payload.get("thinking", self.config.get("thinking"))
        thinking_enabled = (
            self.config.get("provider") == "deepseek_official"
            and isinstance(request_thinking, dict)
            and request_thinking.get("type") == "enabled"
        )
        temperature_configured = request_payload.get("temperature", self.config.get("temperature"))
        top_p_configured = request_payload.get("top_p", self.config.get("top_p"))
        record = {
            **self.trace_context,
            "call_index": call_index,
            "attempt": attempt,
            "call_role": self._call_role(system_prompt, self.trace_context.get("stage")),
            "provider": self.config.get("provider"),
            "base_url": self.config.get("base_url") or self.config.get("endpoint"),
            "request_hash": request_hash,
            "request_id": (response or {}).get("id"),
            "model": (response or {}).get("model", self.config["model"]),
            "received_at": datetime.now(timezone.utc).isoformat(),
            "started_at": started_at,
            "latency_ms": round(latency_ms, 3),
            "max_output_tokens": max_output_tokens,
            "finish_reason": choice.get("finish_reason"),
            **parsed_usage,
            "content_length": len(message.get("content") or ""),
            "content": message.get("content") or "",
            "response": message.get("content") or "",
            "status": "ERROR" if error_stage else "SUCCESS",
            "error": error_stage,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "token_usage": usage,
            "reasoning_content": message.get("reasoning_content") or "",
            "retry_reason": retry_reason,
            "provider_attempts": provider_attempts,
            "thinking": request_thinking,
            "reasoning_effort": request_payload.get("reasoning_effort", self.config.get("reasoning_effort")),
            "temperature_configured": temperature_configured,
            "temperature_effective": (
                "provider_ignored_in_thinking_mode" if thinking_enabled and temperature_configured is not None
                else temperature_configured
            ),
            "top_p_configured": top_p_configured,
            "top_p_effective": (
                "provider_ignored_in_thinking_mode" if thinking_enabled and top_p_configured is not None
                else top_p_configured
            ),
            "error_stage": error_stage,
            "raw_response": raw,
        }
        audit_dir = Path(self.config.get("audit_dir", "outputs/current/intermediate/provider_calls"))
        audit_dir.mkdir(parents=True, exist_ok=True)
        call_id=f"{call_index:05d}"
        record["call_id"]=call_id
        target = audit_dir / f"call_{call_id}_attempt_{attempt}.json"
        if target.exists():
            suffix = uuid.uuid4().hex
            target = audit_dir / f"call_{call_id}_attempt_{attempt}_{suffix}.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)
        self._local.last_audit_path = target

    def complete(self, system: str, user: str) -> LLMCompletion:
        role = "judge" if ("review" in system.lower() or "audit factual" in system.lower()) else "generation"
        self._local.usage_role = role
        if self.call_store is None:
            return self._complete_uncached(system, user)
        key = "response:" + self.request_identity(system, user)
        with self.call_store.transaction() as db:
            cached = self.call_store.get(db, key)
            if cached is not None:
                self._local.last_audit_path = None
                self.count_usage(role + "_cache_hits")
                return LLMCompletion(**cached)
            result = self._complete_uncached(system, user)
            self.call_store.put(db, key, asdict(result))
            return result

    def _complete_uncached(self, system: str, user: str) -> LLMCompletion:
        if self.config.get("mode", "mock") == "mock":
            raise ProviderError("MOCK_MODE_DOES_NOT_CALL_PROVIDER")
        key = os.getenv(self.config["api_key_env"])
        if not key:
            raise ProviderConfigurationError("PROVIDER_CREDENTIAL_NOT_LOADED")

        configured = self._configured_max_output_tokens(system)
        retry_ceiling = max(configured, int(self.config.get("max_retry_output_tokens", configured)))
        retry_count = int(self.config.get("truncation_retry_count", 0))
        max_calls = int(self.config.get("max_calls", 0))
        provider_retry_count = int(self.config.get("provider_retry_count", 1))
        backoff_seconds = float(self.config.get("provider_retry_backoff_seconds", 1.0))
        max_output_tokens = configured

        for attempt in range(1, retry_count + 2):
            call_index = self._reserve_call(max_calls)
            payload = {
                "model": self.config["model"],
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": self.config.get("temperature", 0),
                "max_tokens": max_output_tokens,
                "stream": False,
            }
            for optional in ("top_p", "response_format", "seed", "stop", "tools", "tool_choice"):
                if optional in self.config:
                    payload[optional] = self.config[optional]
            if self.config.get("provider") == "deepseek_official":
                if "thinking" in self.config:
                    payload["thinking"] = self.config["thinking"]
                if "reasoning_effort" in self.config:
                    payload["reasoning_effort"] = self.config["reasoning_effort"]
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            request_hash = hashlib.sha256(body).hexdigest()
            request = urllib.request.Request(
                self.config["endpoint"].rstrip("/") + "/chat/completions",
                body,
                {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            )
            data = None
            for provider_attempt in range(1, provider_retry_count + 2):
                role = getattr(self._local, "usage_role", "generation")
                self.count_usage(role + "_calls")
                if provider_attempt > 1 or attempt > 1:
                    self.count_usage(role + "_retries")
                started = datetime.now(timezone.utc)
                started_clock = time.perf_counter()
                print("=" * 60)
                print("LLM CALL DEBUG")
                print("provider:", self.config.get("provider"))
                print("endpoint:", self.config.get("endpoint"))
                print("model:", self.config.get("model"))
                print("api_key_env:", self.config.get("api_key_env"))
                env_name = self.config.get("api_key_env")
                print("key_exists:", bool(os.getenv(env_name)))
                print("=" * 60)
                try:
                    with urllib.request.urlopen(request, timeout=self.config.get("timeout_seconds", 90)) as response:
                        raw = response.read().decode("utf-8")
                    data = json.loads(raw)
                    break
                except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, json.JSONDecodeError) as exc:
                    if isinstance(exc, urllib.error.HTTPError):
                        raw = exc.read().decode("utf-8", errors="replace")
                    status = exc.code if isinstance(exc, urllib.error.HTTPError) else None
                    retryable = status is None or status == 429 or (status is not None and 500 <= status < 600)
                    if retryable and provider_attempt <= provider_retry_count:
                        delay = backoff_seconds * (2 ** (provider_attempt - 1)) + random.random() * 0.25
                        time.sleep(delay)
                        continue
                    http_reason = f"http_{status}" if status is not None else type(exc).__name__
                    self._audit(attempt, request_hash, max_output_tokens, locals().get("raw", ""), None, "provider", http_reason, system, user, started.isoformat(), (time.perf_counter() - started_clock) * 1000, call_index, provider_attempt, payload)
                    if status == 402:
                        error = ProviderBillingError("PROVIDER_INSUFFICIENT_BALANCE")
                        self._fatal_error = error
                        raise error from exc
                    if status in {400, 401, 422}:
                        error = ProviderConfigurationError(f"PROVIDER_CONFIGURATION_ERROR:http_{status}")
                        self._fatal_error = error
                        raise error from exc
                    raise ProviderTransientError("PROVIDER_ERROR") from exc

            assert data is not None
            latency_ms = (time.perf_counter() - started_clock) * 1000

            choice = (data.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            usage = data.get("usage") or {}
            for key, source in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"), ("total_tokens", "total_tokens")):
                if isinstance(usage.get(source), (int, float)):
                    self.count_usage(key, usage[source])
            content = message.get("content") or ""
            reasoning = message.get("reasoning_content") or ""
            finish_reason = choice.get("finish_reason")
            retry_reason = None
            if finish_reason == "length":
                retry_reason = "finish_reason_length"
            elif not content.strip() and reasoning.strip():
                retry_reason = "empty_content_with_reasoning"
            can_retry = retry_reason is not None and attempt <= retry_count and max_output_tokens < retry_ceiling
            self._audit(attempt, request_hash, max_output_tokens, raw, data, None if content else "content", retry_reason if can_retry else None, system, user, started.isoformat(), latency_ms, call_index, provider_attempt, payload)
            if can_retry:
                max_output_tokens = min(max_output_tokens * 2, retry_ceiling)
                continue
            if finish_reason == "length":
                raise GenerationError("GENERATION_TRUNCATED")
            if not content.strip():
                raise GenerationError("GENERATION_EMPTY_CONTENT")
            return LLMCompletion(
                content=content,
                finish_reason=finish_reason,
                reasoning_content=reasoning,
                usage=data.get("usage") or {},
                request_id=data.get("id"),
                model=data.get("model"),
                attempt=attempt,
                max_output_tokens=max_output_tokens,
            )
        raise ProviderError("PROVIDER_ERROR")

    def health_check(self, max_tokens: int = 24) -> dict[str, Any]:
        """Issue exactly one lightweight request without business parsing/retry."""
        if self.config.get("mode", "mock") == "mock":
            raise ProviderError("MOCK_MODE_DOES_NOT_CALL_PROVIDER")
        key = os.getenv(self.config["api_key_env"])
        if not key:
            raise ProviderConfigurationError("PROVIDER_CREDENTIAL_NOT_LOADED")
        call_index = self._reserve_call(int(self.config.get("max_calls", 0)))
        payload = {
            "model": self.config["model"],
            "messages": [
                {"role": "system", "content": self.HEALTH_SYSTEM_PROMPT},
                {"role": "user", "content": "OK"},
            ],
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if self.config.get("provider") == "deepseek_official":
            payload["thinking"] = {"type": "disabled"}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request_hash = hashlib.sha256(body).hexdigest()
        request = urllib.request.Request(
            self.config["endpoint"].rstrip("/") + "/chat/completions",
            body,
            {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        started = datetime.now(timezone.utc)
        started_clock = time.perf_counter()
        raw = ""
        try:
            with urllib.request.urlopen(request, timeout=self.config.get("timeout_seconds", 90)) as response:
                raw = response.read().decode("utf-8")
            data = json.loads(raw)
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, json.JSONDecodeError) as exc:
            status = exc.code if isinstance(exc, urllib.error.HTTPError) else None
            if isinstance(exc, urllib.error.HTTPError):
                raw = exc.read().decode("utf-8", errors="replace")
            self._audit(1, request_hash, int(max_tokens), raw, None, "provider", f"http_{status}" if status else type(exc).__name__, self.HEALTH_SYSTEM_PROMPT, "OK", started.isoformat(), (time.perf_counter() - started_clock) * 1000, call_index, 1, payload)
            if status == 402:
                self._fatal_error = ProviderBillingError("PROVIDER_INSUFFICIENT_BALANCE")
                raise self._fatal_error from exc
            if status in {400, 401, 422}:
                self._fatal_error = ProviderConfigurationError(f"PROVIDER_CONFIGURATION_ERROR:http_{status}")
                raise self._fatal_error from exc
            raise ProviderTransientError("PROVIDER_HEALTH_CHECK_FAILED") from exc
        content = str((((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""))
        latency_ms = (time.perf_counter() - started_clock) * 1000
        self._audit(1, request_hash, int(max_tokens), raw, data, None if content.strip() else "content", None, self.HEALTH_SYSTEM_PROMPT, "OK", started.isoformat(), latency_ms, call_index, 1, payload)
        if not content.strip():
            raise ProviderTransientError("PROVIDER_HEALTH_EMPTY_CONTENT")
        return {"status": "PASS", "provider": self.config["provider"], "model": data.get("model", self.config["model"]), "base_url": self.config.get("base_url") or self.config["endpoint"], "latency_ms": round(latency_ms, 3)}
