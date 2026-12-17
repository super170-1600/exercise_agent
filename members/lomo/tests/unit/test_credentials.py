from __future__ import annotations

import os

from reverseie.config.credentials import credential_diagnostic, load_project_environment


def test_project_env_overrides_system_value(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "system-secret")
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=project-secret\n", encoding="utf-8")

    names = load_project_environment(tmp_path)

    assert os.environ["DEEPSEEK_API_KEY"] == "project-secret"
    diagnostic = credential_diagnostic("DEEPSEEK_API_KEY", names)
    assert diagnostic.key_source == "project_env"
    assert diagnostic.present is True
    assert diagnostic.length == len("project-secret")
    assert diagnostic.prefix == "proj***"


def test_system_value_is_fallback_when_project_key_is_absent(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "system-secret")
    monkeypatch.setenv("DEEPSEEK_MODEL", "system-model")
    (tmp_path / ".env").write_text("DEEPSEEK_MODEL=deepseek-flash\n", encoding="utf-8")

    names = load_project_environment(tmp_path)

    assert os.environ["DEEPSEEK_API_KEY"] == "system-secret"
    assert os.environ["DEEPSEEK_MODEL"] == "deepseek-flash"
    assert credential_diagnostic("DEEPSEEK_API_KEY", names).key_source == "system_env"


def test_missing_key_is_reported_without_a_prefix(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    (tmp_path / ".env").write_text("", encoding="utf-8")

    names = load_project_environment(tmp_path)
    diagnostic = credential_diagnostic("DEEPSEEK_API_KEY", names)

    assert diagnostic.key_source == "missing"
    assert diagnostic.present is False
    assert diagnostic.length == 0
    assert diagnostic.prefix == ""
