from __future__ import annotations

import io
import json
import urllib.error

import pytest

from reverseie.core import ProviderBillingError, ProviderConfigurationError
from reverseie.generation import LLMClient, parse_usage, resolve_provider_config


class Response:
    status = 200

    def __init__(self, payload: dict):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode()


def completion() -> dict:
    return {
        "id": "request-1",
        "model": "deepseek-v4-pro",
        "choices": [{"message": {"content": "{}", "reasoning_content": "r"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 100,
            "prompt_cache_hit_tokens": 60,
            "prompt_cache_miss_tokens": 40,
            "completion_tokens": 20,
            "total_tokens": 120,
            "completion_tokens_details": {"reasoning_tokens": 12},
        },
    }


def config(tmp_path, **overrides):
    value = {
        "mode": "live",
        "provider": "deepseek_official",
        "model": "deepseek-v4-pro",
        "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
        "temperature": 0,
        "max_output_tokens": 1536,
        "max_calls": 10,
        "provider_retry_count": 2,
        "provider_retry_backoff_seconds": 0,
        "audit_dir": str(tmp_path),
        "thinking": {"type": "enabled"},
        "reasoning_effort": "high",
    }
    value.update(overrides)
    return value


def http_error(status: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://api.deepseek.com/chat/completions",
        status,
        "error",
        {},
        io.BytesIO(b'{"error":"fixture"}'),
    )


def test_official_defaults_and_no_fallback(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    resolved = resolve_provider_config({"mode": "live", "provider": "deepseek_official"})
    assert resolved["endpoint"] == "https://api.deepseek.com"
    assert resolved["model"] == "deepseek-v4-flash"
    assert resolved["api_key_env"] == "DEEPSEEK_API_KEY"
    assert resolved["thinking"] == {"type": "enabled"}
    assert resolved["reasoning_effort"] == "high"
    assert resolved["allow_provider_fallback"] is False


def test_request_snapshot_and_usage_audit(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return Response(completion())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = LLMClient(config(tmp_path, top_p=0.9, response_format={"type": "json_object"}))
    result = client.complete("system unchanged", "user unchanged")
    assert result.content == "{}"
    assert captured["url"] == "https://api.deepseek.com/chat/completions"
    assert captured["payload"] == {
        "model": "deepseek-v4-pro",
        "messages": [
            {"role": "system", "content": "system unchanged"},
            {"role": "user", "content": "user unchanged"},
        ],
        "temperature": 0,
        "max_tokens": 1536,
        "stream": False,
        "top_p": 0.9,
        "response_format": {"type": "json_object"},
        "thinking": {"type": "enabled"},
        "reasoning_effort": "high",
    }
    audit = json.loads(next(tmp_path.glob("call_*.json")).read_text(encoding="utf-8"))
    assert audit["provider"] == "deepseek_official"
    assert audit["prompt_cache_hit_rate"] == 0.6
    assert audit["reasoning_tokens"] == 12
    assert audit["total_tokens"] == 120
    assert audit["temperature_configured"] == 0
    assert audit["temperature_effective"] == "provider_ignored_in_thinking_mode"
    assert audit["top_p_configured"] == 0.9
    assert audit["top_p_effective"] == "provider_ignored_in_thinking_mode"


def test_health_check_is_exactly_one_request_without_business_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    calls = 0

    def fake_urlopen(request, timeout):
        nonlocal calls
        calls += 1
        payload = json.loads(request.data)
        assert payload["max_tokens"] == 24
        assert payload["thinking"] == {"type": "disabled"}
        return Response(
            {
                "id": "health-1",
                "model": "deepseek-v4-pro",
                "choices": [{"message": {"content": "OK"}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9},
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = LLMClient(config(tmp_path, truncation_retry_count=5))
    assert client.health_check() ["status"] == "PASS"
    assert calls == 1
    assert client.calls == 1
    audit = json.loads(next(tmp_path.glob("call_*.json")).read_text(encoding="utf-8"))
    assert audit["call_role"] == "provider_health"
    assert audit["finish_reason"] == "length"
    assert audit["thinking"] == {"type": "disabled"}


def test_usage_parser_does_not_double_count_components():
    parsed = parse_usage(completion()["usage"])
    assert parsed["prompt_tokens"] == 100
    assert parsed["prompt_cache_hit_tokens"] + parsed["prompt_cache_miss_tokens"] == 100
    assert parsed["completion_tokens"] == 20
    assert parsed["reasoning_tokens"] == 12
    assert parsed["total_tokens"] == 120


def test_402_opens_billing_circuit(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    monkeypatch.setattr("urllib.request.urlopen", lambda *_args, **_kwargs: (_ for _ in ()).throw(http_error(402)))
    client = LLMClient(config(tmp_path))
    with pytest.raises(ProviderBillingError, match="PROVIDER_INSUFFICIENT_BALANCE"):
        client.complete("s", "u")
    with pytest.raises(ProviderBillingError, match="PROVIDER_INSUFFICIENT_BALANCE"):
        client.complete("s", "another")
    assert client.calls == 1


@pytest.mark.parametrize("status", [400, 401, 422])
def test_invalid_configuration_fails_fast(status, tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    calls = 0

    def fail(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise http_error(status)

    monkeypatch.setattr("urllib.request.urlopen", fail)
    client = LLMClient(config(tmp_path))
    with pytest.raises(ProviderConfigurationError):
        client.complete("s", "u")
    assert calls == 1


@pytest.mark.parametrize("status", [429, 500, 503])
def test_transient_http_status_retries_without_billing_break(status, tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    calls = 0

    def flaky(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise http_error(status)
        return Response(completion())

    monkeypatch.setattr("urllib.request.urlopen", flaky)
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    client = LLMClient(config(tmp_path))
    assert client.complete("s", "u").content == "{}"
    assert calls == 2
    assert client._fatal_error is None


def test_bailian_is_explicit_historical_provider(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    resolved = resolve_provider_config(
        {
            "mode": "live",
            "provider": "bailian",
            "endpoint": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "api_key_env": "DASHSCOPE_API_KEY",
            "model": "deepseek-v4-pro",
        }
    )
    assert resolved["provider"] == "bailian"
    assert resolved["api_key_env"] == "DASHSCOPE_API_KEY"
