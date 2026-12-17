import json
from pathlib import Path

import yaml

from reverseie.pipeline import run


def _run_once(root: Path, workspace: Path) -> list[tuple[str, str, object]]:
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "pyproject.toml").write_text(
        "[project]\nname='test'\n", encoding="utf-8"
    )
    (workspace / "src" / "reverseie").mkdir(parents=True)
    pipeline_path = root / "configs/pipeline/production.yaml"
    config = yaml.safe_load(pipeline_path.read_text(encoding="utf-8"))
    config["output_root"] = str(workspace / "output")
    local = workspace / "production.yaml"
    local.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    for include in config["includes"].values():
        target = workspace / include
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((pipeline_path.parent / include).resolve().read_bytes())
    run(local)
    rows = [json.loads(line) for line in (workspace / "output/final/train_pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    return [(row["canonical_text"], row["instruction"], row["gold_answer"]) for row in rows]


def test_mock_pipeline_is_semantically_deterministic_for_same_seed(tmp_path):
    root = Path(__file__).parents[2]
    first = _run_once(root, tmp_path / "first")
    second = _run_once(root, tmp_path / "second")
    assert first
    assert first == second
