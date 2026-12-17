from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping

from reverseie.core import ConfigurationError


DEEPSEEK_OFFICIAL = "deepseek_official"
BAILIAN = "bailian"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-v4-flash"


@dataclass(frozen=True)
class ProviderIdentity:
    name: str
    base_url: str
    model: str
    api_key_env: str


def _configured_provider(config: Mapping[str, Any]) -> str:
    explicit = config.get("provider") or os.getenv("LLM_PROVIDER")
    if explicit:
        return {"deepseek": DEEPSEEK_OFFICIAL}.get(str(explicit).strip().lower(), str(explicit).strip().lower())
    endpoint = str(config.get("base_url") or config.get("endpoint") or "")
    if "dashscope" in endpoint or "aliyuncs" in endpoint:
        return BAILIAN
    return DEEPSEEK_OFFICIAL


def resolve_provider_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve provider connection settings without changing prompt semantics."""

    resolved = dict(config)
    if resolved.get("mode", "live") == "mock":
        resolved.setdefault("provider", _configured_provider(resolved))
        return resolved

    provider = _configured_provider(resolved)
    if provider == DEEPSEEK_OFFICIAL:
        base_url = os.getenv("DEEPSEEK_BASE_URL", DEEPSEEK_BASE_URL).rstrip("/")
        resolved.update(
            provider=DEEPSEEK_OFFICIAL,
            base_url=base_url,
            endpoint=base_url,
            api_key_env="DEEPSEEK_API_KEY",
            model=os.getenv("DEEPSEEK_MODEL") or resolved.get("model") or DEEPSEEK_MODEL,
        )
        resolved.setdefault("thinking", {"type": "enabled"})
        resolved.setdefault("reasoning_effort", "high")
    elif provider == BAILIAN:
        endpoint = str(resolved.get("endpoint") or resolved.get("base_url") or "").rstrip("/")
        if not endpoint:
            raise ConfigurationError("BAILIAN_ENDPOINT_REQUIRED")
        resolved.update(
            provider=BAILIAN,
            endpoint=endpoint,
            base_url=endpoint,
            api_key_env=str(resolved.get("api_key_env") or "DASHSCOPE_API_KEY"),
        )
    else:
        raise ConfigurationError(f"UNSUPPORTED_LLM_PROVIDER:{provider}")

    fallback_env = os.getenv("ALLOW_PROVIDER_FALLBACK", "false").strip().lower()
    fallback_requested = bool(resolved.get("allow_provider_fallback", False)) or fallback_env in {
        "1", "true", "yes", "on"
    }
    if fallback_requested:
        raise ConfigurationError("AUTOMATIC_PROVIDER_FALLBACK_FORBIDDEN")
    resolved["allow_provider_fallback"] = False
    return resolved


def provider_identity(config: Mapping[str, Any]) -> ProviderIdentity:
    resolved = resolve_provider_config(config)
    return ProviderIdentity(
        name=str(resolved["provider"]),
        base_url=str(resolved.get("base_url") or resolved.get("endpoint")),
        model=str(resolved["model"]),
        api_key_env=str(resolved["api_key_env"]),
    )
