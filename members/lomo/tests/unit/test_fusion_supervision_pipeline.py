from copy import deepcopy
import json
import pytest
from reverseie.core import TaskPair
from reverseie.augmentation.fusion import FieldFusion, StructuredCodeFusion, build_context
from reverseie.supervision import PositiveBuilder, NegativeBuilder
from reverseie.augmentation.fusion.experiment import run_fusion_experiment


def fixture(serializer="direct_json_object"):
    from reverseie.pairing.serializers import default_registry
    rows = [{"name": "A", "price": 10, "color": "red"},
            {"name": "B", "price": 20, "color": "blue"}]
    schema = {k: k for k in rows[0]}
    pair = TaskPair(task_view_id="base1", group_id="g1", source_id="s1", domain="retail",
        language="en", instruction_language="en", canonical_text="A has price 10 and color red.",
        header_type="fixed_header", selected_canonical_fields=list(schema), surface_schema=schema,
        instruction="Extract name, price and color for A as " + ("Markdown" if serializer == "markdown_table" else "JSON") + ".",
        serializer=serializer, gold_answer=default_registry.serialize(serializer, schema, [rows[0]]),
        gold_lineage=[dict(record_key="target", canonical_field=k, surface_field=k, value=v, evidence=str(v))
                      for k, v in rows[0].items()])
    context = build_context(pair, rows, {"target": rows[0]}, scenario="row_competition", entity_fields=["name"])
    return pair, rows, context


@pytest.mark.parametrize("method", [FieldFusion, StructuredCodeFusion])
@pytest.mark.parametrize("serializer", ["direct_json_object", "columns_rows_json", "markdown_table"])
def test_shared_input_supervision_preserves_facts_and_gold(method, serializer):
    pair, rows, context = fixture(serializer)
    before = deepcopy(pair.to_dict())
    sample = method().generate(pair, context)
    snapshot = deepcopy(sample.to_dict())
    assert not {"output", "gold_output", "negative_label", "error_type", "wrong_answer"} & set(snapshot)
    assert sample.source_lineage["target_records"] == {"target": rows[0]}
    assert sample.source_lineage["context_records"] == [rows[1]]
    positive = PositiveBuilder().build(sample, pair)
    positive_before = deepcopy(positive.to_dict())
    negatives = NegativeBuilder(value_fields=["price"], entity_fields=["name"],
        binding_fields=["color"], schema_confusions={"price": "cost"}).build(sample, positive)
    assert {n.strategy for n in negatives} == {"value_swap", "entity_swap", "attribute_binding_swap", "schema_confusion"}
    for n in negatives:
        assert n.input == sample.input_text == positive.canonical_text
        assert n.instruction == pair.instruction
        assert n.gold_output == pair.gold_answer == positive.gold_answer
        assert n.output != n.gold_output
        assert n.changes[0]["fusion_id"] == sample.fusion_id
    assert pair.to_dict() == before
    assert positive.to_dict() == positive_before
    assert sample.to_dict() == snapshot
    if isinstance(negatives[0].gold_output, dict):
        negatives[0].gold_output.clear()
        assert positive.to_dict() == positive_before


def test_negative_rejects_different_input_and_tampered_gold():
    pair, _, context = fixture()
    sample = StructuredCodeFusion().generate(pair, context)
    positive = PositiveBuilder().build(sample, pair)
    positive.canonical_text += " other text"
    with pytest.raises(ValueError, match="INPUT_MISMATCH"):
        NegativeBuilder().build(sample, positive)
    positive = PositiveBuilder().build(sample, pair)
    positive.gold_answer["price"] = 99
    with pytest.raises(ValueError, match="GOLD_LINEAGE_CONFLICT"):
        NegativeBuilder().build(sample, positive)


def test_no_context_means_no_candidate_swaps_and_open_schema_is_not_negative():
    pair, rows, _ = fixture()
    pair.header_type = "open_header"
    context = build_context(pair, rows, {"target": rows[0]})
    sample = FieldFusion().generate(pair, context)
    positive = PositiveBuilder().build(sample, pair)
    assert NegativeBuilder(value_fields=["price"], schema_confusions={"price": "cost"}).build(sample, positive) == []


def test_experiment_exports_input_pool_separately_from_supervision(tmp_path):
    pair, _, context = fixture()
    report = run_fusion_experiment([pair], {pair.task_view_id: context}, tmp_path, selector_policy="legacy_optional")
    pool = [json.loads(x) for x in (tmp_path / "fusion_text_pool.jsonl").read_text().splitlines()]
    negatives = [json.loads(x) for x in (tmp_path / "fusion_negative_pairs.jsonl").read_text().splitlines()]
    assert report["fusion_sample_count"] == 1
    assert report["negative_count"] == len(negatives) > 0
    by_id = {s["fusion_id"]: s for s in pool}
    for negative in negatives:
        assert negative["input"] == by_id[negative["changes"][0]["fusion_id"]]["input_text"]
    assert all("error_type" not in s and "gold_answer" not in s for s in pool)
    competition_assets = [json.loads(x) for x in (tmp_path / "generated/competition/competition_pairs.jsonl").read_text().splitlines()]
    assert competition_assets
    assert all(row["asset_metadata"]["asset_type"] == "competition" for row in competition_assets)
    assert all(row["asset_metadata"]["parent_sample_id"] == pair.task_view_id for row in competition_assets)
    manifest = json.loads((tmp_path / "generated/manifest.json").read_text())
    assert manifest["assets"]["base"] == 1
    assert manifest["assets"]["competition"] == len(competition_assets)
    assert manifest["assets"]["negative"] == len(negatives)
    competition_ids = {
        row["asset_metadata"]["sample_id"] for row in competition_assets
    }
    negative_assets = [json.loads(x) for x in (tmp_path / "generated/negative/negative_pairs.jsonl").read_text().splitlines()]
    assert all(
        row["asset_metadata"]["parent_sample_id"] in competition_ids
        for row in negative_assets
    )


def test_pair_type_counts_records_and_rejects_malformed_multi_target(tmp_path):
    pair, rows, context = fixture()
    assert pair.audit_metadata["pair_type"] == "single_target"
    data = deepcopy(pair.to_dict())
    data["task_view_id"] = "multi"
    data["gold_lineage"].append(dict(record_key="other", canonical_field="price", surface_field="price", value=20, evidence="20"))
    multi = TaskPair(**data)
    assert multi.audit_metadata["pair_type"] == "multi_target"
    with pytest.raises(ValueError, match="TARGET_COVERAGE_INCOMPLETE"):
        build_context(multi, rows, {"target": rows[0], "other": rows[1]})
    with pytest.raises(ValueError, match="DISTRACTOR_LEAKAGE"):
        StructuredCodeFusion().generate(multi, context)
    multi.audit_metadata["pair_type"] = "single_target"
    with pytest.raises(ValueError, match="DISTRACTOR_LEAKAGE"):
        StructuredCodeFusion().generate(multi, context)
    multi.audit_metadata["pair_type"] = "multi_target"
    before = deepcopy(multi.to_dict())
    report = run_fusion_experiment([pair, multi], {pair.task_view_id: context, multi.task_view_id: context}, tmp_path, selector_policy="legacy_optional")
    assert report["excluded_multi_target_ids"] == []
    assert report["groups"]["baseline"]["accepted"] == 2
    assert report["groups"]["structured_code"]["accepted"] == 1
    assert report["groups"]["structured_code"]["rejected"] == 1
    assert multi.to_dict() == before


def test_execution_and_export_match_compatibility_facade(tmp_path):
    from reverseie.augmentation.fusion.experiment import execute_fusion_experiment
    from reverseie.dataset.exporting.fusion import export_experiment

    pair, _, context = fixture()
    contexts = {pair.task_view_id: context}
    result = execute_fusion_experiment([pair], contexts, selector_policy="legacy_optional")
    export_experiment(result, tmp_path / "explicit")
    report = run_fusion_experiment([pair], contexts, tmp_path / "facade", selector_policy="legacy_optional")
    assert report == result.report
    explicit = tmp_path / "explicit"
    facade = tmp_path / "facade"
    explicit_files = {p.relative_to(explicit) for p in explicit.rglob("*") if p.is_file()}
    facade_files = {p.relative_to(facade) for p in facade.rglob("*") if p.is_file()}
    assert explicit_files == facade_files
    for path in explicit_files:
        assert (explicit / path).read_bytes() == (facade / path).read_bytes()


def test_invalid_evaluation_leaves_no_export_artifacts(tmp_path):
    pair, _, context = fixture()
    destination = tmp_path / "experiment"
    with pytest.raises(ValueError, match="EVALUATOR_METRICS_INVALID"):
        run_fusion_experiment([pair], {pair.task_view_id: context}, destination,
                              evaluator=lambda name, pairs: {}, selector_policy="legacy_optional")
    assert not destination.exists()


def test_export_refuses_overwrite_and_invalid_group(tmp_path):
    from reverseie.augmentation.fusion.experiment import execute_fusion_experiment
    from reverseie.dataset.exporting.fusion import export_experiment

    pair, _, context = fixture()
    result = execute_fusion_experiment([pair], {pair.task_view_id: context}, selector_policy="legacy_optional")
    destination = tmp_path / "experiment"
    export_experiment(result, destination)
    before = {
        p.relative_to(destination): p.read_bytes()
        for p in destination.rglob("*")
        if p.is_file()
    }
    with pytest.raises(ValueError, match="OUTPUT_ALREADY_EXISTS"):
        export_experiment(result, destination)
    assert before == {
        p.relative_to(destination): p.read_bytes()
        for p in destination.rglob("*")
        if p.is_file()
    }
    result.groups["../invalid"] = []
    with pytest.raises(ValueError, match="EXPORT_GROUP_INVALID"):
        export_experiment(result, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_shared_validation_rejects_missing_target_evidence():
    from dataclasses import replace
    from reverseie.supervision.validation import validate_supervision

    pair, _, context = fixture()
    sample = StructuredCodeFusion().generate(pair, context)
    sample = replace(sample, input_text="No target values are present.")
    with pytest.raises(ValueError, match="TARGET_EVIDENCE_MISSING"):
        validate_supervision(sample, pair)


def test_contract_import_compatibility():
    from reverseie.core.contracts import FusionSample as CoreFusionSample
    from reverseie.augmentation.fusion import FusionContext, FusionSample
    from reverseie.augmentation.fusion import base

    assert FusionContext is base.FusionContext
    assert (
        FusionSample
        is CoreFusionSample
        is base.FusionSample
    )
