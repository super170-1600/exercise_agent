"""Canonical reading and manifest-scoped overwrite regressions."""
from copy import deepcopy
import json

import pytest

from reverseie.core.contracts import CalibratedNegativeSample, NegativeSample, SelectionSpec, TaskPair
from reverseie.dataset.exporting import DataAssetExporter, Exporter, decode_asset, read_assets
from reverseie.dataset.exporting.assets import ASSET_FILENAMES
from reverseie.augmentation.fusion.experiment import execute_fusion_experiment
from reverseie.dataset.exporting.fusion import export_experiment
from test_core_migration_guards import selected_fixture


def snapshot(path):
    return {p.relative_to(path).as_posix(): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def objects():
    pair, _, context = selected_fixture()
    result = execute_fusion_experiment([pair], {pair.task_view_id: context})
    negative = result.negatives[0]
    return {
        "base": pair, "competition": result.groups["structured_code"][0],
        "negative": negative,
        "calibrated_negative": CalibratedNegativeSample(**negative.to_dict(),
            positive_score=-0.2, negative_score=-0.4, margin=0.2,
            calibration={"scores": (1, 2)}, negative_output=negative.output),
    }


@pytest.mark.parametrize("kind", list(ASSET_FILENAMES))
def test_all_contracts_roundtrip(tmp_path, kind):
    obj = objects()[kind]
    if isinstance(obj, TaskPair):
        obj.audit_metadata["example_tuple"] = ("a", ("b",))
        obj.audit_metadata["selection_spec"] = SelectionSpec.from_dict(obj.audit_metadata["selection_spec"])
        obj.header_mode = None
    before = deepcopy(obj.to_dict())
    DataAssetExporter(tmp_path).export(kind, [obj])
    asset = read_assets(tmp_path / ASSET_FILENAMES[kind])[0]
    assert type(asset.payload) is type(obj)
    assert asset.payload.to_dict() == before
    if isinstance(obj, TaskPair):
        assert isinstance(asset.payload.audit_metadata["selection_spec"], SelectionSpec)
        assert isinstance(asset.payload.audit_metadata["example_tuple"], tuple)
    assert decode_asset(json.dumps(asset.to_dict())).payload.to_dict() == before
    assert obj.to_dict() == before


@pytest.mark.parametrize("kind", list(ASSET_FILENAMES))
@pytest.mark.parametrize("field", ["sample_id", "parent_sample_id"])
def test_metadata_id_conflicts_rejected(tmp_path, kind, field):
    DataAssetExporter(tmp_path).export(kind, [objects()[kind]])
    row = json.loads((tmp_path / ASSET_FILENAMES[kind]).read_text())
    row["asset_metadata"][field] = "wrong"
    with pytest.raises(ValueError, match="DATA_ASSET_ID_CONFLICT"):
        decode_asset(row)


def test_internal_negative_base_id_conflict(tmp_path):
    DataAssetExporter(tmp_path).export("negative", [objects()["negative"]])
    row = json.loads((tmp_path / ASSET_FILENAMES["negative"]).read_text())
    row["positive_pair_id"] = "different-base"
    with pytest.raises(ValueError, match="DATA_ASSET_ID_CONFLICT"):
        decode_asset(row)


def test_redundant_competition_id_conflict(tmp_path):
    DataAssetExporter(tmp_path).export("competition", [objects()["competition"]])
    row = json.loads((tmp_path / ASSET_FILENAMES["competition"]).read_text())
    row["asset_metadata"]["metadata"]["fusion_id"] = "conflict"
    with pytest.raises(ValueError, match="DATA_ASSET_ID_CONFLICT"):
        decode_asset(row)


def test_old_canonical_fixture_is_readable():
    from pathlib import Path
    root = Path(__file__).parents[1] / "fixtures/framework_regression_baseline/generated"
    for kind in ("base", "competition", "negative"):
        assets = read_assets(root / ASSET_FILENAMES[kind])
        assert assets
        assert all(asset.asset_metadata.asset_type == kind for asset in assets)


@pytest.mark.parametrize("value,code", [
    ("{", "DATA_ASSET_JSON_INVALID"),
    ("[]", "DATA_ASSET_PAYLOAD_INVALID"),
    ({}, "DATA_ASSET_METADATA_MISSING"),
    ({"asset_metadata": None}, "DATA_ASSET_METADATA_INVALID"),
    ({"asset_metadata": {"asset_type": "other"}}, "DATA_ASSET_TYPE_UNSUPPORTED"),
])
def test_stable_read_errors(value, code):
    with pytest.raises(ValueError, match=code):
        decode_asset(value)


def test_first_repeat_overwrite_and_user_file(tmp_path):
    row = {"task_view_id": "one"}
    exporter = DataAssetExporter(tmp_path)
    exporter.export("base", [row])
    (tmp_path / "user.txt").write_text("keep")
    before = snapshot(tmp_path)
    for current in (exporter, DataAssetExporter(tmp_path)):
        with pytest.raises(ValueError, match="OUTPUT_ALREADY_EXISTS"):
            current.export("base", [row])
        assert snapshot(tmp_path) == before
    DataAssetExporter(tmp_path, overwrite=True).export("base", [{"task_view_id": "two"}])
    assert json.loads((tmp_path / "base/train_pairs.jsonl").read_text())["task_view_id"] == "two"
    assert (tmp_path / "user.txt").read_text() == "keep"


def test_stale_subtypes_removed_only_if_manifest_owned(tmp_path):
    DataAssetExporter(tmp_path).export("negative", [
        {"negative_id": "n1", "error_type": "old"}], classify_by_subtype=True)
    user = tmp_path / "negative/user.txt"
    user.write_text("keep")
    DataAssetExporter(tmp_path, overwrite=True).export("negative", [
        {"negative_id": "n2", "error_type": "new"}], classify_by_subtype=True)
    assert not (tmp_path / "negative/by_type/old.jsonl").exists()
    assert (tmp_path / "negative/by_type/new.jsonl").exists()
    assert user.read_text() == "keep"


def test_subtype_collision_preserves_all_old_assets(tmp_path):
    DataAssetExporter(tmp_path).export("negative", [{"negative_id": "n", "error_type": "old"}],
                                       classify_by_subtype=True)
    (tmp_path / "negative/by_type/new.jsonl").write_text("user")
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="OUTPUT_NOT_OWNED"):
        DataAssetExporter(tmp_path, overwrite=True).export("negative", [
            {"negative_id": "n2", "error_type": "new"}], classify_by_subtype=True)
    assert snapshot(tmp_path) == before


def test_invalid_subtype_does_not_clean_existing_assets(tmp_path):
    DataAssetExporter(tmp_path).export("negative", [])
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="SUBTYPE_INVALID"):
        DataAssetExporter(tmp_path, overwrite=True).export("negative", [
            {"negative_id": "n", "error_type": "../bad"}], classify_by_subtype=True)
    assert snapshot(tmp_path) == before


def test_unowned_collision_cannot_be_overwritten(tmp_path):
    path = tmp_path / "base/train_pairs.jsonl"
    path.parent.mkdir()
    path.write_text("user content")
    with pytest.raises(ValueError, match="OUTPUT_NOT_OWNED"):
        DataAssetExporter(tmp_path, overwrite=True).export("base", [])
    assert path.read_text() == "user content"


@pytest.mark.parametrize("name", ["../outside", "/outside", "C:/outside", "base/../../outside", "base/file:stream"])
def test_out_of_bounds_manifest_refused_before_deletion(tmp_path, name):
    DataAssetExporter(tmp_path).export("base", [])
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"].append(name)
    path.write_text(json.dumps(manifest))
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="MANIFEST_PATH_INVALID"):
        DataAssetExporter(tmp_path, overwrite=True).export("base", [])
    assert snapshot(tmp_path) == before


def test_reset_manifest_is_memory_only(tmp_path):
    exporter = DataAssetExporter(tmp_path / "new")
    exporter.reset_manifest()
    assert not (tmp_path / "new").exists()
    exporter.export("base", [])
    before = snapshot(tmp_path)
    exporter.reset_manifest()
    assert exporter.manifest()["total"] == 0
    assert snapshot(tmp_path) == before
    with pytest.raises(ValueError, match="OUTPUT_ALREADY_EXISTS"):
        exporter.export("negative", [])


def test_old_count_only_manifest_is_not_deletion_authority(tmp_path):
    (tmp_path / "manifest.json").write_text('{"assets":{"base":1}}')
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="MANIFEST_OWNERSHIP_MISSING"):
        DataAssetExporter(tmp_path, overwrite=True).export("base", [])
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("writer", ["fusion", "pipeline"])
def test_generated_only_blocks_legacy_writes(tmp_path, writer):
    DataAssetExporter(tmp_path / "generated").export("base", [])
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="OUTPUT_ALREADY_EXISTS"):
        if writer == "fusion":
            export_experiment(execute_fusion_experiment([], {}), tmp_path)
        else:
            Exporter(tmp_path).write([], [], [], [], [], [], {})
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("writer", ["fusion", "pipeline"])
def test_legacy_and_generated_share_overwrite_policy(tmp_path, writer):
    def write(overwrite=False):
        if writer == "fusion":
            return export_experiment(execute_fusion_experiment([], {}), tmp_path, overwrite=overwrite)
        return Exporter(tmp_path).write([], [], [], [], [], [], {}, overwrite=overwrite)
    write()
    user = tmp_path / "notes.txt"
    user.write_text("user")
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="OUTPUT_ALREADY_EXISTS"):
        write()
    assert snapshot(tmp_path) == before
    write(overwrite=True)
    assert snapshot(tmp_path) == before


def test_pipeline_optional_outputs_are_manifest_owned(tmp_path):
    exporter = Exporter(tmp_path)
    exporter.write([], [], [], [], [], [], {}, dataset_information={}, all_candidate_pairs=[])
    assert (tmp_path / "final/all_candidate_pairs.jsonl").exists()
    exporter.write([], [], [], [], [], [], {}, overwrite=True)
    assert not (tmp_path / "final/all_candidate_pairs.jsonl").exists()
    assert not (tmp_path / "intermediate/dataset_information.json").exists()
