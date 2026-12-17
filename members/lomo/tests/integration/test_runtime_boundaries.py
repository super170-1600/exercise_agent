import json
import logging
from pathlib import Path

import pytest

from reverseie.config import load_experiment_config
from reverseie.config.runs import record_run, record_provider_identity
from reverseie.core import ConfigurationError
from reverseie.generation.llm_client import LLMClient
from reverseie.generation.providers import resolve_provider_config
from reverseie.pipeline import load_pipeline_sources

ROOT = Path(__file__).resolve().parents[2]


def source_config(path, mode="live"):
    return {"source_path": str(path), "generation": {"mode": mode},
            "runtime_arguments": {"config_path": "retail-live.yaml"}}


def test_explicit_existing_source_preserves_retail(tmp_path):
    path = tmp_path / "retail.jsonl"
    path.write_text(json.dumps({"source_id": "retail", "domain": "retail_transaction",
                               "records": [{"quantity": 2}]}) + "\n")
    config = source_config(path)
    config["source"] = {"datasets": [{"path": "must-not-replace-retail.csv"}]}
    sources = load_pipeline_sources(config, tmp_path)
    assert len(sources) == 1
    assert sources[0].domain == "retail_transaction"
    assert sources[0].records == [{"quantity": 2}]


@pytest.mark.parametrize("mode", ["live", "mock"])
def test_missing_explicit_source_never_falls_back(tmp_path, monkeypatch, mode):
    path = tmp_path / "retail-missing.jsonl"
    config = source_config(path, mode)
    config["source_mode"] = "synthetic"
    monkeypatch.setattr("reverseie.pipeline.SourceDiversifier", lambda *a: pytest.fail("synthetic fallback"))
    with pytest.raises(ConfigurationError) as error:
        load_pipeline_sources(config, tmp_path)
    assert "SOURCE_FILE_NOT_FOUND" in str(error.value)
    assert str(path.resolve()) in str(error.value)
    assert "retail-live.yaml" in str(error.value)
    assert "requested=" in str(error.value)


def test_empty_explicit_source_never_falls_back(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    with pytest.raises(ConfigurationError, match="SOURCE_EMPTY"):
        load_pipeline_sources(source_config(path), tmp_path)


def test_live_without_source_requires_explicit_demo():
    with pytest.raises(ConfigurationError, match="SOURCE_REQUIRED"):
        load_pipeline_sources({"generation": {"mode": "live"}}, ROOT)


def test_declared_synthetic_remains_supported():
    config = load_experiment_config(ROOT / "configs/pipeline/production.yaml")
    assert config["source_mode"] == "synthetic"
    assert load_pipeline_sources(config, ROOT)


@pytest.mark.parametrize("name,domain", [
    ("production.stock-retest-live.yaml", "stock_fundamentals"),
    ("production.government-finance-retest-live.yaml", "government_finance"),
])
def test_maintained_retest_sources_resolve(name, domain, tmp_path, monkeypatch):
    config = load_experiment_config(ROOT / "configs/pipeline" / name)
    monkeypatch.chdir(tmp_path)
    sources = load_pipeline_sources(config, ROOT)
    assert sources and all(source.domain == domain for source in sources)
    assert config["source"]["datasets"][0]["path"].startswith("data/source/tables/legacy/")


def test_deepseek_identity_isolated_and_secret_free(monkeypatch, caplog, tmp_path):
    for name in ["DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL", "ALLOW_PROVIDER_FALLBACK"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "bailian")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated.invalid")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://unrelated.invalid")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "secret-deepseek-test")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "secret-bailian-test")
    config = {"mode": "live", "provider": "deepseek_official", "model": "deepseek-v4-flash",
              "endpoint": "https://dashscope.aliyuncs.com", "api_key_env": "DASHSCOPE_API_KEY"}
    with caplog.at_level(logging.INFO, logger="reverseie"):
        with record_run({}, None, tmp_path):
            client = LLMClient(config)
            record_provider_identity(client.config)
    identity = json.loads((tmp_path / "metadata.json").read_text())["provider_identity"]
    assert identity == {"provider": "deepseek_official", "model": "deepseek-v4-flash",
                        "base_url": "https://api.deepseek.com", "credential_env": "DEEPSEEK_API_KEY"}
    assert "Provider: deepseek_official" in caplog.text
    assert "Credential source: DEEPSEEK_API_KEY" in caplog.text
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert "secret-deepseek-test" not in path.read_text()
            assert "secret-bailian-test" not in path.read_text()
    assert "secret-deepseek-test" not in caplog.text


def test_bailian_does_not_read_deepseek_connection(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://deepseek.invalid")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-test")
    monkeypatch.setenv("LLM_PROVIDER", "deepseek_official")
    config = resolve_provider_config({"provider": "bailian", "mode": "live",
                                      "endpoint": "https://dashscope.aliyuncs.com", "model": "qwen-test"})
    assert config["endpoint"] == "https://dashscope.aliyuncs.com"
    assert config["model"] == "qwen-test"
    assert config["api_key_env"] == "DASHSCOPE_API_KEY"


def test_empty_configured_source_does_not_become_mock():
    with pytest.raises(ConfigurationError, match="SOURCE_EMPTY"):
        load_pipeline_sources({"source": {}, "generation": {"mode": "mock"}}, ROOT)
