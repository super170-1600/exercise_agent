"""Offline contract tests; never contact a provider."""
import json
from copy import deepcopy

import pytest

from reverseie.augmentation.fusion.call_policy import precheck
from reverseie.generation.call_store import CallStore, canonical_hash
from reverseie.quality.combined_fusion_judge import parse_combined, CombinedFusionJudge
from test_fusion_layer import fixture, naturalness, FakeLLM
from test_provider_migration import Response, completion, config
from reverseie.generation import LLMClient


def combined():
    return {"fact_review": {"status": "PASS", "issues": []}, "naturalness": naturalness()}


def test_combined_preserves_dimensions_and_ignores_extra_fields():
    value = combined()
    value["explanation"] = "extra"
    value["naturalness"]["extra"] = True
    fact, judgment = parse_combined(json.dumps(value))
    assert fact == value["fact_review"]
    assert judgment == naturalness()


@pytest.mark.parametrize("corrupt", ["missing", "wrong_type", "ambiguous", "invalid"])
def test_combined_malformed_is_not_pass(corrupt):
    value = combined()
    if corrupt == "missing":
        del value["naturalness"]["coherence_score"]
    elif corrupt == "wrong_type":
        value["fact_review"]["issues"] = "none"
    elif corrupt == "ambiguous":
        value["fact_review"]["status"] = "maybe"
    with pytest.raises(ValueError):
        parse_combined("{" if corrupt == "invalid" else json.dumps(value))


def test_combined_keeps_naturalness_hard_gate():
    value = combined()
    value["naturalness"]["schema_order_dependency_detected"] = True
    _, judgment = parse_combined(json.dumps(value))
    assert judgment["overall_status"] == "FAIL"


def test_judge_format_retry_is_bounded():
    llm = FakeLLM()
    llm.responses = [{}, {}]
    with pytest.raises(ValueError, match="SCHEMA_INVALID"):
        CombinedFusionJudge(llm).evaluate([], "text", [], "discourse_fusion", "en", [])
    assert len(llm.calls) == 2


def test_precheck_structural_failure_needs_no_llm():
    pair, _, context = fixture()
    pair.gold_lineage[0]["value"] = 999
    with pytest.raises(ValueError, match="FACT_CHANGED"):
        precheck(pair, context, {})


def test_durable_cache_and_canonical_identity(tmp_path):
    path = tmp_path / "cache.sqlite"
    key = canonical_hash({"b": 2, "a": 1})
    assert key == canonical_hash({"a": 1, "b": 2})
    assert key != canonical_hash({"a": 1, "b": 3})
    store = CallStore(path)
    with store.transaction() as db:
        store.put(db, key, {"content": "saved"})
    resumed = CallStore(path)
    with resumed.transaction() as db:
        assert resumed.get(db, key) == {"content": "saved"}


def test_client_resume_cache_and_prompt_config_invalidation(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-test")
    calls = []
    def respond(*args, **kwargs):
        calls.append(args)
        return Response(completion())
    monkeypatch.setattr("urllib.request.urlopen", respond)
    first = LLMClient(config(tmp_path))
    first.complete("generation", "same input")
    resumed = LLMClient(config(tmp_path))
    resumed.complete("generation", "same input")
    assert len(calls) == 1
    assert resumed.usage.snapshot()["total"]["generation_cache_hits"] == 1
    resumed.complete("generation revision", "same input")
    LLMClient(config(tmp_path, temperature=0.5)).complete("generation", "same input")
    assert len(calls) == 3


def test_judge_text_and_candidate_identity_separate_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-test")
    calls = []
    def respond(*args, **kwargs):
        calls.append(args)
        return Response(completion())
    monkeypatch.setattr("urllib.request.urlopen", respond)
    client = LLMClient(config(tmp_path))
    for identity, text in [("A", "text"), ("A", "text"), ("B", "text"), ("B", "changed")]:
        with client.candidate_scope(identity, {"bucket": "test"}):
            client.complete("Review quality", text)
    assert len(calls) == 3
    totals = client.usage.snapshot()["total"]
    assert totals["judge_calls"] == 3
    assert totals["judge_cache_hits"] == 1
    assert totals["total_tokens"] == 360
