from pathlib import Path

from reverseie.config import find_repository_root


def test_nested_pipeline_config_finds_repository_root(tmp_path: Path):
    repository = tmp_path / "tmp_repo"
    config = repository / "configs" / "pipeline" / "test.yaml"
    config.parent.mkdir(parents=True)
    (repository / "src" / "reverseie").mkdir(parents=True)
    (repository / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    (repository / ".env").write_text("TEST_ONLY=value\n", encoding="utf-8")
    config.write_text("test: true\n", encoding="utf-8")

    root = find_repository_root(config.parent)

    assert root == repository
    assert root / ".env" == repository / ".env"
    assert root / ".env" != repository / "configs" / ".env"
