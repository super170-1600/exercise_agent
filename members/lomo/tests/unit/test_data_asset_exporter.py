import json

from reverseie.dataset.exporting import DataAssetExporter


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_base_sample_is_exported_with_source_and_trace_metadata(tmp_path):
    source = {
        "task_view_id": "pair-1",
        "source_id": "source-1",
        "trace_id": "trace-1",
        "gold_answer": {"name": "Alice"},
    }
    exporter = DataAssetExporter(tmp_path)
    exporter.export(
        "base",
        [source],
        source_provenance={
            "source-1": {
                "source_dataset": "people",
                "source_table": "people.csv",
            }
        },
    )

    rows = read_jsonl(tmp_path / "base/train_pairs.jsonl")
    descriptor = rows[0]["asset_metadata"]
    assert descriptor == {
        "sample_id": "pair-1",
        "asset_type": "base",
        "subtype": None,
        "source_dataset": "people",
        "source_table": "people.csv",
        "generation_stage": "pipeline",
        "parent_sample_id": None,
        "metadata": {"trace_id": "trace-1"},
    }
    assert "asset_metadata" not in source


def test_negative_sample_uses_existing_subtype_and_parent(tmp_path):
    exporter = DataAssetExporter(tmp_path)
    exporter.export(
        "negative",
        [{
            "negative_id": "neg-1",
            "positive_pair_id": "pair-1",
            "source_id": "source-1",
            "error_type": "value_swap",
            "strategy": "value_swap",
            "difficulty": "hard",
        }],
    )

    row = read_jsonl(tmp_path / "negative/negative_pairs.jsonl")[0]
    descriptor = row["asset_metadata"]
    assert descriptor["asset_type"] == "negative"
    assert descriptor["subtype"] == "value_swap"
    assert descriptor["parent_sample_id"] == "pair-1"
    assert descriptor["metadata"]["strategy"] == "value_swap"


def test_negative_subtype_export_is_optional_and_reuses_existing_names(tmp_path):
    exporter = DataAssetExporter(tmp_path)
    exporter.export(
        "negative",
        [
            {"negative_id": "n1", "error_type": "value_swap"},
            {"negative_id": "n2", "error_type": "schema_confusion"},
            {"negative_id": "n3", "error_type": "schema_confusion"},
        ],
        classify_by_subtype=True,
    )

    assert len(read_jsonl(
        tmp_path / "negative/by_type/value_swap.jsonl"
    )) == 1
    assert len(read_jsonl(
        tmp_path / "negative/by_type/schema_confusion.jsonl"
    )) == 2


def test_competition_sample_uses_fusion_lineage(tmp_path):
    exporter = DataAssetExporter(tmp_path)
    exporter.export(
        "competition",
        [{
            "task_view_id": "pair-1",
            "source_id": "source-1",
            "audit_metadata": {"fusion": {
                "fusion_id": "fusion-1",
                "base_task_view_id": "pair-1",
                "fusion_method": "structured_code",
                "fusion_scenario": "row_competition",
            }},
        }],
    )

    descriptor = read_jsonl(
        tmp_path / "competition/competition_pairs.jsonl"
    )[0]["asset_metadata"]
    assert descriptor["sample_id"] == "fusion-1"
    assert descriptor["asset_type"] == "competition"
    assert descriptor["subtype"] == "structured_code"
    assert descriptor["parent_sample_id"] == "pair-1"


def test_manifest_counts_canonical_assets_and_negative_subtypes(tmp_path):
    exporter = DataAssetExporter(tmp_path)
    exporter.export("base", [{"task_view_id": "p1"}, {"task_view_id": "p2"}])
    exporter.export("negative", [
        {"negative_id": "n1", "error_type": "value_swap"},
        {"negative_id": "n2", "error_type": "entity_swap"},
    ])
    manifest = exporter.export(
        "competition", [{"fusion_id": "f1", "fusion_method": "field"}]
    )

    assert manifest["total"] == 5
    assert manifest["assets"] == {"base": 2, "negative": 2, "competition": 1}
    assert manifest["negative_subtypes"] == {
        "value_swap": 1,
        "entity_swap": 1,
    }
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest


def test_calibrated_negative_interface_keeps_scores_in_descriptor(tmp_path):
    exporter = DataAssetExporter(tmp_path)
    exporter.export("calibrated_negative", [{
        "negative_id": "n1",
        "positive_pair_id": "p1",
        "error_type": "value_swap",
        "positive_score": -0.2,
        "negative_score": -0.4,
        "margin": 0.2,
    }])

    row = read_jsonl(
        tmp_path / "calibrated_negative/calibrated_negative_pairs.jsonl"
    )[0]
    assert row["asset_metadata"]["metadata"]["margin"] == 0.2
    assert row["margin"] == 0.2
