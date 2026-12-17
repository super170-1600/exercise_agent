import json
from pathlib import Path

import pytest
import yaml

import reverseie.pipeline as pipeline_module
from reverseie.config import load_experiment_config
from reverseie.core import GeneratedDocument, GenerationError, ProviderError, TaskPair
from reverseie.pipeline import run
from reverseie.generation import TextGenerator
from reverseie.quality import PairValidator, TextValidator


def test_minimal_pipeline(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    (tmp_path / "src" / "reverseie").mkdir(parents=True)
    root=Path(__file__).parents[2]; cfg=yaml.safe_load((root/"configs/pipeline/production.yaml").read_text(encoding="utf-8"));cfg["output_root"]=str(tmp_path/"data")
    local=tmp_path/"production.yaml";local.write_text(yaml.safe_dump(cfg,allow_unicode=True),encoding="utf-8")
    for name in cfg["includes"].values():
        target=tmp_path/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((root/"configs/pipeline"/name).resolve().read_bytes())
    report=run(local);pairs=[json.loads(x) for x in (tmp_path/"data/final/train_pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    first_export=(tmp_path/"data/final/train_pairs.jsonl").read_text(encoding="utf-8")
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="OUTPUT_ALREADY_EXISTS"):
        run(local)
    assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    run(local, overwrite=True)
    assert (tmp_path/"data/final/train_pairs.jsonl").read_text(encoding="utf-8")==first_export
    assert pairs and report["provider_calls"]==0
    assert all("asset_metadata" not in pair for pair in pairs)
    asset_pairs = [json.loads(x) for x in (tmp_path/"data/generated/base/train_pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["task_view_id"] for row in asset_pairs] == [row["task_view_id"] for row in pairs]
    assert all(row["asset_metadata"]["asset_type"] == "base" for row in asset_pairs)
    assert report["generated_data_assets"]["assets"]["base"] == len(pairs)
    assert {x["header_type"] for x in pairs}=={"fixed_header","open_header"}
    assert len({x["task_view_id"] for x in pairs})==len(pairs)
    assert len({x["instruction"] for x in pairs})>1
    assert all("instruction_variant" in x["audit_metadata"] for x in pairs)
    assert len({x["group_id"] for x in pairs})==report["accepted_texts"]
    assert len({len(x["selected_canonical_fields"]) for x in pairs})>1
    assert len({sum(x["group_id"]==g for x in pairs) for g in {x["group_id"] for x in pairs}})>1
    assert all(row["evidence"] in pair["canonical_text"] for pair in pairs for row in pair["gold_lineage"])
    assert "table_contribution" in report
    assert "source_family_contribution" in report
    assert "text_duplicate_statistics" in report
    assert "cross_split_duplicate_statistics" in report
    assert "unique_task_structure_fingerprints" in report
    assert json.loads((tmp_path/"data/generated/manifest.json").read_text())["total"] == len(pairs)
    assert (tmp_path/"data/rejected/rejected_pairs.jsonl").exists()
    for name in ("source_records.jsonl","generated_documents.jsonl","cleaned_field_pools.jsonl","task_views.jsonl"):
        assert (tmp_path/"data/intermediate"/name).exists()
    pools=[json.loads(x) for x in (tmp_path/"data/intermediate/cleaned_field_pools.jsonl").read_text(encoding="utf-8").splitlines()]
    assert pools and all(row["field_bindings"] for row in pools)

def test_placeholder_is_explainably_rejected():
    errors=TextValidator().validate(GeneratedDocument("s","Patient {{NAME}} attended.",[]))
    assert errors==["PLACEHOLDER_PRESENT"]

def test_actual_chinese_is_not_mistaken_for_mojibake():
    errors=TextValidator().validate(GeneratedDocument("s","学生的出勤率为 87%，审查日期为 2025-07-06。",[]))
    assert errors==[]

def test_mojibake_is_rejected_at_text_and_pair_layers():
    corrupted="鍦?Beacon Academy锛屽鐢熺殑鍑哄嫟鐜囦负 87%"
    assessment=TextValidator().assess(GeneratedDocument("s",corrupted,[]))
    assert "POSSIBLE_TEXT_ENCODING_CORRUPTION" in assessment["warnings"]
    assert "TEXT_ENCODING_CORRUPTION" not in assessment["hard_errors"]
    pair=TaskPair("tv","g","s","education","zh","zh","正文","fixed_header",["attendance_rate"],{"鍑哄嫟鐜?":"attendance_rate"},"璇蜂粠姝ｆ枃鎻愬彇鍑哄嫟鐜?","direct_json_object",{"鍑哄嫟鐜?":87},[{"evidence":"87%"}],False,{"fallback_reason":None})
    assert "TASK_ENCODING_CORRUPTION" in PairValidator().validate(pair)

def test_text_quality_rejects_non_passage_and_language_mismatch():
    validator=TextValidator()
    assert "TEXT_NOT_NATURAL_PASSAGE" in validator.validate(GeneratedDocument("s",'{"answer": 1}',[]),"en")
    assessment=validator.assess(GeneratedDocument("s","This passage contains only English words.",[]),"zh")
    assert "TEXT_LANGUAGE_MISMATCH" in assessment["warnings"]
    assert assessment["hard_errors"]==[]


def _local_pipeline_config(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname='test'\n", encoding="utf-8"
    )
    (tmp_path / "src" / "reverseie").mkdir(parents=True)
    root = Path(__file__).parents[2]
    config_path = root / "configs/pipeline/production.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["output_root"] = str(tmp_path / "data")
    local = tmp_path / "production.yaml"
    local.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    for include in config["includes"].values():
        target = tmp_path / include
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((config_path.parent / include).resolve().read_bytes())
    return local


def test_expected_generation_error_becomes_rejection(tmp_path, monkeypatch):
    def expected_failure(self, source, trace_context=None, **kwargs):
        raise GenerationError("PROVIDER_ERROR")

    monkeypatch.setattr(TextGenerator, "generate", expected_failure)
    report = run(_local_pipeline_config(tmp_path))
    rejected = [
        json.loads(line)
        for line in (tmp_path / "data/rejected/rejected_pairs.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert report["generated_texts"] == 0
    assert rejected
    assert {row["reject_reason"][0] for row in rejected} == {"PROVIDER_ERROR"}


def test_unexpected_generation_error_propagates(tmp_path, monkeypatch):
    def programming_error(self, source, trace_context=None, **kwargs):
        raise ValueError("programming bug")

    monkeypatch.setattr(TextGenerator, "generate", programming_error)
    with pytest.raises(ValueError, match="programming bug"):
        run(_local_pipeline_config(tmp_path))


def test_pipeline_config_loads_dotenv_from_repository_root(monkeypatch):
    root = Path(__file__).parents[2]
    loaded_paths = []

    def record_dotenv(path, override=False):
        loaded_paths.append(Path(path))
        return True

    monkeypatch.setattr(pipeline_module, "load_dotenv", record_dotenv)
    _, _, repository_root = pipeline_module.load_runtime_config(
        root / "configs/pipeline/production.yaml"
    )

    assert repository_root == root
    assert loaded_paths == [root / ".env"]


def test_missing_live_credential_fails_before_source_loop(monkeypatch, tmp_path):
    root = Path(__file__).parents[2]
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    (tmp_path / "src/reverseie").mkdir(parents=True)
    config = load_experiment_config(
        root / "configs/pipeline/live-smoke.yaml"
    )
    config.pop("includes", None)  # Sections are already resolved; freeze them locally.
    config["output_root"] = str(tmp_path / "output")
    config["source_path"] = str(tmp_path / "nonexistent-source-records.jsonl")
    provider = config["generation"]["provider"]
    provider["api_key_env"] = "REVERSEIE_TEST_MISSING_CREDENTIAL"
    provider["audit_dir"] = str(tmp_path / "provider_calls")
    monkeypatch.delenv(provider["api_key_env"], raising=False)
    local_config = tmp_path / "live-smoke.yaml"
    local_config.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(pipeline_module, "load_dotenv", lambda *args, **kwargs: False)

    def source_loop_must_not_start(*args, **kwargs):
        raise AssertionError("source loop started before credential preflight")

    monkeypatch.setattr(
        pipeline_module,
        "load_pipeline_sources",
        source_loop_must_not_start,
    )
    with pytest.raises(ProviderError, match="PROVIDER_CREDENTIAL_NOT_LOADED"):
        run(local_config)

    metadata = json.loads((tmp_path / "output/metadata.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "failed"
    assert metadata["error_type"] == "ProviderError"
    assert Path(metadata["output_root"]) == tmp_path / "output"
    assert sorted(p.relative_to(tmp_path / "output").as_posix()
                  for p in (tmp_path / "output").rglob("*") if p.is_file()) == [
        "config.yaml", "logs/run.log", "metadata.json", "metrics.json"
    ]
