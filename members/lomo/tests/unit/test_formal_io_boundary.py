"""Public asset boundary and domain-consumer integration regressions."""
import ast
import json
from pathlib import Path

import pytest

from reverseie.dataset.exporting import (
    DataAssetExporter, decode_asset, encode_asset, iter_assets, iter_domain_objects,
)
from test_asset_io_boundaries import objects


@pytest.mark.parametrize("kind", ["base", "competition", "negative", "calibrated_negative"])
def test_public_record_and_domain_reader_roundtrip(tmp_path, kind):
    obj = objects()[kind]
    record = encode_asset(obj)
    assert record["asset_metadata"]["asset_type"] == kind
    assert decode_asset(json.dumps(record)).payload.to_dict() == obj.to_dict()
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(record) + "\n\n", encoding="utf-8")
    assert next(iter_domain_objects(path)).to_dict() == obj.to_dict()
    envelope = next(iter_assets(path))
    assert encode_asset(envelope) == envelope.to_dict()
    with pytest.raises(ValueError, match="TYPE_CONFLICT"):
        DataAssetExporter(tmp_path / "bad").export("negative" if kind != "negative" else "base", [envelope])
    assert not (tmp_path / "bad").exists()


def test_canonical_calibration_consumes_domains_and_preserves_provenance(tmp_path):
    from reverseie.evaluation import NegativeCalibrator
    from reverseie.evaluation import CalibrationConfig, PairTokenScores

    class StubScorer:
        def score_pair(self, instruction, input_text, positive, negative):
            return PairTokenScores([-0.2, -0.4], [-0.4, -0.6], {"backend": "test_fixture"})
    from reverseie.core.contracts import CalibratedNegativeSample
    obj = objects()["negative"]
    source = tmp_path / "source"
    DataAssetExporter(source).export("negative", [obj], source_provenance={
        obj.source_id: {"source_dataset": "original", "source_table": "table"},
    })
    path = source / "negative/negative_pairs.jsonl"
    before = path.read_bytes()
    engine = NegativeCalibrator(StubScorer(), CalibrationConfig("mean", 0.0, 0.2, 1.0))
    result = engine.calibrate_file(path, tmp_path / "out")
    assert result["total_negatives"] == 1
    loaded = next(iter_assets(tmp_path / "out/generated/calibrated_negative/calibrated_negative_pairs.jsonl"))
    assert isinstance(loaded.payload, CalibratedNegativeSample)
    assert loaded.asset_metadata.source_dataset == "original"
    assert loaded.asset_metadata.source_table == "table"
    assert loaded.payload.positive_pair_id == obj.positive_pair_id
    assert loaded.payload.margin == pytest.approx(0.2)
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="OUTPUT_ALREADY_EXISTS"):
        engine.calibrate_file(path, tmp_path / "out")
    engine.calibrate_file(path, tmp_path / "out", overwrite=True)


def test_business_modules_do_not_interpret_canonical_storage():
    root = Path(__file__).parents[2] / "src/reverseie"
    violations = []
    for path in root.rglob("*.py"):
        relative = path.relative_to(root).as_posix()
        if relative.startswith(("dataset/exporting/", "core/contracts/")):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in {
                "asset_metadata", "asset_type", "base/train_pairs.jsonl",
                "negative/negative_pairs.jsonl", "competition/competition_pairs.jsonl",
            }:
                violations.append((relative, node.lineno, node.value))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in {"TaskPair", "NegativeSample"} and any(k.arg is None for k in node.keywords):
                    violations.append((relative, node.lineno, "raw contract restoration"))
    assert violations == []


def test_task_evidence_adapter_validates_canonical_ids(tmp_path):
    from reverseie.dataset.exporting import iter_task_evidence
    record = encode_asset(objects()["base"])
    path = tmp_path / "evidence.jsonl"
    path.write_text(json.dumps(record), encoding="utf-8")
    evidence = next(iter_task_evidence(path))
    assert evidence.canonical_text == objects()["base"].canonical_text
    record["asset_metadata"]["sample_id"] = "bad"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="ID_CONFLICT"):
        list(iter_task_evidence(path))
    path.write_text('{"canonical_text":"legacy","gold_lineage":[]}', encoding="utf-8")
    assert next(iter_task_evidence(path)).canonical_text == "legacy"


def test_streaming_reader_does_not_skip_later_invalid_record(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(encode_asset(objects()["base"])) + "\n{", encoding="utf-8")
    reader = iter_domain_objects(path)
    assert next(reader).task_view_id == objects()["base"].task_view_id
    with pytest.raises(ValueError, match="DATA_ASSET_JSON_INVALID"):
        next(reader)
