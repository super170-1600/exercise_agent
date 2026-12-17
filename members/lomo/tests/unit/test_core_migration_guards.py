"""Regression coverage for the four migration correctness boundaries."""
from dataclasses import replace
import json
from pathlib import Path

import pytest
import yaml

from reverseie.application import PostFusionWorkflow
from reverseie.augmentation.fusion import StructuredCodeFusion
from reverseie.augmentation.fusion.experiment import execute_fusion_experiment
from reverseie.dataset.exporting.fusion import export_experiment
from reverseie.augmentation.fusion.modes import GROUP_MODES, normalize_llm_mode
from reverseie.config import load_experiment_config
from reverseie.core import ConfigurationError
from reverseie.core.contracts.selection import full_selection
from reverseie.pipeline import run
from reverseie.supervision import CompetitionAwareNegativeBuilder, PositiveBuilder
from reverseie.task import TaskSpecification, scope_instruction

from test_fusion_layer import fixture, FakeLLM


def selected_fixture():
    pair, rows, context = fixture()
    spec = replace(TaskSpecification.from_pair(pair), target_selector={"name": "Alice"})
    pair.audit_metadata["task_spec"] = spec.to_dict()
    pair.audit_metadata["selection_spec"] = full_selection(spec).to_dict()
    pair.instruction = scope_instruction(pair.instruction, spec, "en")
    return pair, rows, context


@pytest.mark.parametrize("value", [None, False, {}, {"enabled": False}])
def test_retired_config_fails_before_run_artifacts(tmp_path, value):
    output = tmp_path / "run"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"negative_generation": value, "output_root": str(output)}))
    before = set(tmp_path.rglob("*"))
    with pytest.raises(ConfigurationError, match="NEGATIVE_GENERATION_RETIRED.*PostFusionWorkflow"):
        run(path)
    assert set(tmp_path.rglob("*")) == before


def test_retired_config_inheritance_and_override(tmp_path):
    from reverseie.config.loader import experiment_config_override
    parent = tmp_path / "parent.yaml"
    parent.write_text("negative_generation: null\n")
    child = tmp_path / "child.yaml"
    child.write_text("extends: parent.yaml\n")
    with pytest.raises(ConfigurationError, match="NEGATIVE_GENERATION_RETIRED"):
        load_experiment_config(child)
    with experiment_config_override(child, {"negative_generation": False}):
        with pytest.raises(ConfigurationError, match="NEGATIVE_GENERATION_RETIRED"):
            load_experiment_config(child)


def test_new_config_runs_normally(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='test'\n")
    (tmp_path / "src/reverseie").mkdir(parents=True)
    root = Path(__file__).parents[2]
    config = load_experiment_config(root / "configs/pipeline/production.yaml")
    config["output_root"] = str(tmp_path / "run")
    config.pop("includes", None)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    run(path)
    assert (tmp_path / "run/generated/manifest.json").is_file()


@pytest.mark.parametrize("value", ["absent", None])
def test_default_requires_selector(value):
    pair, _, context = fixture()
    if value is None:
        pair.audit_metadata["selection_spec"] = None
    with pytest.raises(ValueError, match="SELECTION_SPEC_REQUIRED"):
        PostFusionWorkflow().run(pair, context, StructuredCodeFusion())


def test_metadata_selector_without_visible_instruction_rejected():
    pair, _, context = selected_fixture()
    pair.instruction = "Extract age as JSON."
    with pytest.raises(ValueError, match="SELECTION_INSTRUCTION_INVALID"):
        PostFusionWorkflow().run(pair, context, StructuredCodeFusion())


def test_selector_must_remain_visible_in_final_input():
    pair, _, context = selected_fixture()

    class DropsIdentity:
        def generate(self, pair, context):
            return replace(StructuredCodeFusion().generate(pair, context),
                           input_text="The ages are 31 and 32. Bob lives in Lyon.")

    with pytest.raises(ValueError, match="SELECTION_INPUT_EVIDENCE_MISSING"):
        PostFusionWorkflow().run(pair, context, DropsIdentity())


def test_visible_selector_passes_and_legacy_requires_opt_in():
    pair, _, context = selected_fixture()
    result = PostFusionWorkflow().run(pair, context, StructuredCodeFusion())
    assert 'name = "Alice"' in result.competition_pair.instruction
    assert "Alice" in result.competition_pair.canonical_text
    old, _, context = fixture()
    assert PostFusionWorkflow(selector_policy="legacy_optional").run(
        old, context, StructuredCodeFusion()).competition_pair.gold_answer == old.gold_answer
    assert PostFusionWorkflow().selector_policy is None


def test_missing_target_evidence_rejects_all_competition_negatives():
    pair, _, context = selected_fixture()
    sample = StructuredCodeFusion().generate(pair, context)
    positive = PositiveBuilder().build(sample, pair)
    sample = replace(sample, input_text="Bob is 32 years old and lives in Lyon.")
    positive.canonical_text = sample.input_text
    negatives = []
    with pytest.raises(ValueError, match="^FUSION_TARGET_EVIDENCE_MISSING$"):
        negatives.extend(CompetitionAwareNegativeBuilder().build(sample, positive))
    assert negatives == []


@pytest.mark.parametrize("mutation,code", [
    ("instruction", "SELECTION_INSTRUCTION_INVALID"),
    ("gold", "SUPERVISION_GOLD_LINEAGE_CONFLICT"),
    ("input", "NEGATIVE_POSITIVE_INPUT_MISMATCH"),
])
def test_competition_builder_uses_shared_contract(mutation, code):
    pair, _, context = selected_fixture()
    sample = StructuredCodeFusion().generate(pair, context)
    positive = PositiveBuilder().build(sample, pair)
    if mutation == "instruction":
        positive.instruction = "Extract age as JSON."
    elif mutation == "gold":
        positive.gold_answer = {"age": 32}
    else:
        positive.canonical_text = "Different passage"
    with pytest.raises(ValueError, match=code):
        CompetitionAwareNegativeBuilder().build(sample, positive)


@pytest.mark.parametrize("mode", list(GROUP_MODES))
def test_registered_groups_export_with_matching_asset_counts(tmp_path, mode):
    pair, _, context = selected_fixture()
    result = execute_fusion_experiment([pair], {pair.task_view_id: context})
    if mode != "baseline":
        result.groups[mode] = result.groups.pop("structured_code")
    export_experiment(result, tmp_path)
    assert (tmp_path / (mode + "_pairs.jsonl")).is_file()
    manifest = json.loads((tmp_path / "generated/manifest.json").read_text())
    assert manifest["assets"]["competition"] == sum(len(v) for k, v in result.groups.items() if k != "baseline")
    assert manifest["assets"]["negative"] == len((tmp_path / "fusion_negative_pairs.jsonl").read_text().splitlines())


def test_discourse_execution_exports_end_to_end(tmp_path):
    pair, _, context = selected_fixture()
    llm = FakeLLM()
    llm.responses[0] = {
        "text": "Alice is 31 and lives in Paris, while Bob is 32 and lives in Lyon.",
        "record_evidence": [["Alice is 31 and lives in Paris"], ["Bob is 32 and lives in Lyon"]],
    }
    result = execute_fusion_experiment([pair], {pair.task_view_id: context},
                                     llm=llm, llm_rendering_modes=["discourse_fusion"])
    assert len(result.groups["discourse_fusion"]) == 1
    export_experiment(result, tmp_path)
    assert len((tmp_path / "discourse_fusion_pairs.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("mode", ["../evil", "a/b", "a\\b", "C:evil", "unknown", "", "Discourse"])
def test_invalid_modes_fail_before_export(tmp_path, mode):
    with pytest.raises(ValueError, match="FUSION_EXPORT_GROUP_INVALID"):
        execute_fusion_experiment([], {}, llm_rendering_modes=[mode])
    result = execute_fusion_experiment([], {})
    result.groups[mode] = []
    destination = tmp_path / "export"
    with pytest.raises(ValueError, match="FUSION_EXPORT_GROUP_INVALID"):
        export_experiment(result, destination)
    assert not destination.exists()


def test_legacy_llm_name_resolves_from_same_registry():
    assert normalize_llm_mode("llm") == "recordwise_natural"
