from pathlib import Path

import pytest

from reverseie.config import find_repository_root
from reverseie.core import ConfigurationError, ProviderError
from reverseie.pipeline import preflight_provider_credentials


def test_project_root_is_discovered_by_pyproject_marker(tmp_path):
    project_root = tmp_path / "project"
    config_path = project_root / "configs" / "pipeline" / "smoke.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("includes: {}\n", encoding="utf-8")
    (project_root / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    (project_root / "src" / "reverseie").mkdir(parents=True)

    assert find_repository_root(config_path) == project_root


def test_project_root_requires_pyproject_marker(tmp_path):
    config_path = tmp_path / "configs" / "pipeline" / "smoke.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("includes: {}\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="REPOSITORY_ROOT_NOT_FOUND"):
        find_repository_root(config_path)


def test_live_provider_credential_preflight_fails_fast(monkeypatch):
    monkeypatch.delenv("REVERSEIE_TEST_API_KEY", raising=False)
    config = {
        "generation": {
            "mode": "live",
            "provider": {"api_key_env": "REVERSEIE_TEST_API_KEY"},
        }
    }

    with pytest.raises(ProviderError, match="PROVIDER_CREDENTIAL_NOT_LOADED"):
        preflight_provider_credentials(config)


def test_mock_provider_does_not_require_credentials(monkeypatch):
    monkeypatch.delenv("REVERSEIE_TEST_API_KEY", raising=False)
    config = {
        "generation": {
            "mode": "mock",
            "provider": {"api_key_env": "REVERSEIE_TEST_API_KEY"},
        }
    }

    preflight_provider_credentials(config)
