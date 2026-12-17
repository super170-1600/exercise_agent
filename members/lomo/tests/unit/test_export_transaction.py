"""Failure injection across canonical, legacy, manifests and stale cleanup."""
import json
from pathlib import Path

import pytest

from reverseie.dataset.exporting import DataAssetExporter, Exporter, iter_assets
from reverseie.dataset.exporting.fusion import export_experiment
from reverseie.dataset.exporting import transaction as tx
from reverseie.augmentation.fusion.experiment import execute_fusion_experiment
from test_core_migration_guards import selected_fixture


def snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def result():
    pair, _, context = selected_fixture()
    return execute_fusion_experiment([pair], {pair.task_view_id: context})


def write(root, kind, *, overwrite=False, new=False):
    current = result()
    if kind == "fusion":
        if new:
            current.report["revision"] = "new"
        export_experiment(current, root, overwrite=overwrite)
    elif kind == "pipeline":
        Exporter(root).write([], [], [], current.groups["baseline"], [], [], {},
                             overwrite=overwrite, dataset_information={"new": new})
    else:
        # Full domain objects exercise the canonical codec, not a mock file writer.
        from dataclasses import replace
        negatives = [replace(n, error_type="new" if new else "old") for n in current.negatives]
        DataAssetExporter(root, overwrite=overwrite).export("negative", negatives, classify_by_subtype=True)


def inject(monkeypatch, failure):
    if failure in {"first_asset", "middle_asset", "legacy", "manifest_stage"}:
        original = tx._stage_file
        count = 0

        def stage(path, content):
            nonlocal count
            count += 1
            original(path, content)
            is_manifest = content.lstrip().startswith("{") and '"files":' in content
            is_legacy = '"groups"' in content or '"base_count"' in content or '"fixed_header_ratio"' in content
            if ((failure == "first_asset" and count == 1)
                    or (failure == "middle_asset" and count == 2)
                    or (failure == "legacy" and is_legacy)
                    or (failure == "manifest_stage" and is_manifest)):
                raise OSError("injected stage failure")
        monkeypatch.setattr(tx, "_stage_file", stage)
    elif failure == "validation":
        def validate(*args):
            raise ValueError("injected validation failure")
        monkeypatch.setattr(tx, "_validate", validate)
    elif failure in {"commit_first", "commit_middle", "commit_manifest", "after_replace"}:
        original = tx._install
        count = 0

        def install(source, destination):
            nonlocal count
            count += 1
            fail = ((failure == "commit_first" and count == 1)
                    or (failure == "commit_middle" and count == 2)
                    or (failure == "commit_manifest" and destination.name.endswith("manifest.json")))
            if fail:
                raise OSError("injected commit failure")
            original(source, destination)
            if failure == "after_replace" and count == 2:
                raise OSError("injected post-replace failure")
        monkeypatch.setattr(tx, "_install", install)
    elif failure == "before_stale":
        def cleanup():
            raise OSError("injected before stale cleanup")
        monkeypatch.setattr(tx, "_before_stale_cleanup", cleanup)


FAILURES = ["first_asset", "middle_asset", "manifest_stage", "validation",
            "commit_first", "commit_middle", "commit_manifest", "after_replace", "before_stale"]


@pytest.mark.parametrize("kind", ["canonical", "fusion", "pipeline"])
@pytest.mark.parametrize("failure", FAILURES)
def test_overwrite_failure_restores_exact_old_export(tmp_path, monkeypatch, kind, failure):
    root = tmp_path / "target"
    write(root, kind)
    (root / "user.txt").write_bytes(b"user-owned\x00bytes")
    before = snapshot(tmp_path)
    directories = {p for p in tmp_path.rglob("*") if p.is_dir()}
    inject(monkeypatch, failure)
    with pytest.raises((OSError, ValueError), match="injected"):
        write(root, kind, overwrite=True, new=True)
    assert snapshot(tmp_path) == before
    assert {p for p in tmp_path.rglob("*") if p.is_dir()} == directories


@pytest.mark.parametrize("kind", ["fusion", "pipeline"])
def test_legacy_stage_failure_never_commits_canonical(tmp_path, monkeypatch, kind):
    root = tmp_path / "target"
    write(root, kind)
    before = snapshot(tmp_path)
    inject(monkeypatch, "legacy")
    with pytest.raises(OSError, match="injected"):
        write(root, kind, overwrite=True)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("failure", FAILURES)
def test_first_export_failure_leaves_no_formal_files(tmp_path, monkeypatch, failure):
    root = tmp_path / "new" / "target"
    inject(monkeypatch, failure)
    with pytest.raises((OSError, ValueError), match="injected"):
        write(root, "fusion")
    assert list(tmp_path.iterdir()) == []


def test_stale_cleanup_follows_both_manifests_and_restores_on_failure(tmp_path, monkeypatch):
    root = tmp_path / "target"
    write(root, "canonical")
    old = root / "negative/by_type/old.jsonl"
    before = snapshot(tmp_path)
    original = Path.unlink

    def unlink(path, *args, **kwargs):
        if path == old:
            manifest = json.loads((root / "manifest.json").read_text())
            assert "negative/by_type/new.jsonl" in manifest["files"]
            assert (root / "negative/by_type/new.jsonl").exists()
            original(path, *args, **kwargs)
            raise OSError("injected stale unlink failure")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(OSError, match="injected stale"):
        write(root, "canonical", overwrite=True, new=True)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("kind", ["canonical", "fusion", "pipeline"])
def test_success_and_preflight_preserve_ownership(tmp_path, monkeypatch, kind):
    root = tmp_path / "target"
    write(root, kind)
    (root / "user.txt").write_text("unchanged")
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="OUTPUT_ALREADY_EXISTS"):
        write(root, kind)
    assert snapshot(tmp_path) == before
    original = tx._validate

    def validate(plans, staged):
        assert snapshot(root) == {str(Path(k).relative_to("target")): v for k, v in before.items()}
        original(plans, staged)
    monkeypatch.setattr(tx, "_validate", validate)
    write(root, kind, overwrite=True, new=True)
    assert (root / "user.txt").read_text() == "unchanged"
    for path in root.rglob("*manifest.json"):
        for name in json.loads(path.read_text())["files"]:
            assert (path.parent / name).is_file()
    assert not list(tmp_path.glob(".reverseie-export-*"))
    if kind == "canonical":
        assert not (root / "negative/by_type/old.jsonl").exists()
    if kind == "fusion":
        legacy = [json.loads(line) for line in (root / "structured_code_pairs.jsonl").read_text().splitlines()]
        canonical = list(iter_assets(root / "generated/competition/competition_pairs.jsonl"))
        assert json.loads(json.dumps([obj.payload.to_dict() for obj in canonical])) == legacy


def test_backup_write_failure_preserves_old_version(tmp_path, monkeypatch):
    root = tmp_path / "target"
    write(root, "fusion")
    before = snapshot(tmp_path)
    original = tx.shutil.copy2

    def copy(source, destination):
        original(source, destination)
        raise OSError("injected backup failure")
    monkeypatch.setattr(tx.shutil, "copy2", copy)
    with pytest.raises(OSError, match="injected backup"):
        write(root, "fusion", overwrite=True)
    assert snapshot(tmp_path) == before


def test_separate_asset_root_participates_in_same_transaction(tmp_path, monkeypatch):
    root, assets = tmp_path / "legacy", tmp_path / "canonical"
    pair = result().groups["baseline"][0]

    def run(overwrite=False):
        Exporter(root, asset_root=assets).write([], [], [], [pair], [], [], {}, overwrite=overwrite)
    run()
    before = snapshot(tmp_path)
    inject(monkeypatch, "before_stale")
    with pytest.raises(OSError, match="injected"):
        run(overwrite=True)
    assert snapshot(tmp_path) == before


def test_staged_corruption_is_rejected_before_commit(tmp_path, monkeypatch):
    root = tmp_path / "target"
    write(root, "fusion")
    before = snapshot(tmp_path)
    original = tx._stage_file

    def corrupt(path, content):
        original(path, content + "corrupt")
    monkeypatch.setattr(tx, "_stage_file", corrupt)
    with pytest.raises(ValueError, match="STAGE_INVALID"):
        write(root, "fusion", overwrite=True)
    assert snapshot(tmp_path) == before
