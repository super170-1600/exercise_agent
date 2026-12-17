from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from reverseie.core import TaskPair
from reverseie.augmentation.fusion import (
    FieldFusion, StructuredCodeFusion, LLMFusion, build_context,
)
from reverseie.augmentation.fusion.experiment import run_fusion_experiment
from reverseie.quality.naturalness_judge import SCORES, BOOLS, LISTS


def fixture():
    rows = [{"name": "Alice", "age": 31, "city": "Paris"},
            {"name": "Bob", "age": 32, "city": "Lyon"}]
    pair = TaskPair(
        task_view_id="pair1", group_id="group1", source_id="source1", domain="people",
        language="en", instruction_language="en",
        canonical_text="Alice is 31 years old and lives in Paris.",
        header_type="fixed_header", selected_canonical_fields=["age"],
        surface_schema={"age": "age"}, instruction="Extract age for Alice as JSON.",
        serializer="direct_json_object", gold_answer={"age": 31},
        gold_lineage=[{"record_key": "r1", "canonical_field": "age", "surface_field": "age",
                       "value": 31, "evidence": "31"}],
        pair_gate_status="ACCEPTED")
    context = build_context(pair, rows, {"r1": rows[0]}, selected_fields=("name", "age", "city"),
                            scenario="row_competition", entity_fields=("name",))
    return pair, rows, context


@pytest.mark.parametrize("method", [FieldFusion, StructuredCodeFusion])
def test_fusion_changes_only_input_and_experiment_metadata(method):
    pair, rows, context = fixture()
    before = deepcopy(pair.to_dict())
    original_context = deepcopy(context.to_dict())
    fused = method().fuse(pair, context)
    assert pair.to_dict() == before
    changed = {key for key, value in fused.to_dict().items() if value != before[key]}
    assert changed == {"canonical_text", "audit_metadata"}
    assert fused.gold_answer == pair.gold_answer
    assert fused.gold_lineage == pair.gold_lineage and fused.instruction == pair.instruction
    assert fused.audit_metadata["fusion"]["scenario"] == "row_competition"
    assert context.context_records == [rows[1]]
    assert context.to_dict() == original_context


def test_no_competition_is_valid_for_field_fusion():
    pair, rows, _ = fixture()
    context = build_context(pair, rows, {"r1": rows[0]})
    fused = FieldFusion().fuse(pair, context)
    assert context.context_records == []
    assert "31" in fused.canonical_text and "32" not in fused.canonical_text


def test_unknown_source_and_changed_target_are_rejected():
    pair, rows, context = fixture()
    with pytest.raises(ValueError, match="NOT_IN_SOURCE"):
        build_context(pair, rows, {"r1": {"name": "Alice", "age": 99}})
    with pytest.raises(ValueError, match="FACT_CHANGED"):
        build_context(pair, [{"age": 99}], {"r1": {"age": 99}})
    pair.instruction = "Extract every age as JSON."
    with pytest.raises(ValueError, match="SCOPED"):
        build_context(pair, rows, {"r1": rows[0]}, selected_fields=("name", "age"),
                      scenario="row_competition", entity_fields=("name",))


def naturalness(status="PASS"):
    return {"overall_status": status, **dict.fromkeys(SCORES, 1 if status == "FAIL" else 5),
            **dict.fromkeys(BOOLS, False), **{key: [] for key in LISTS}, "brief_rationale": "Clear."}


class FakeLLM:
    config = {"mode": "live"}
    def __init__(self, passages=None, review=None, judgment=None):
        self.responses = [
            {"passages": passages or ["Alice is 31 years old and lives in Paris.", "Bob is 32 years old and lives in Lyon."]},
            review or {"status": "PASS", "issues": []},
            judgment or naturalness(),
        ]
        self.calls = []
    def complete(self, system, user):
        self.calls.append((system, json.loads(user)))
        return SimpleNamespace(content=json.dumps(self.responses.pop(0)))
    def record_parser_error(self, message):
        pass


def test_llm_fusion_generates_natural_text_and_runs_existing_qc():
    pair, rows, context = fixture()
    llm = FakeLLM()
    fused = LLMFusion(llm).fuse(pair, context)
    assert "Alice is 31" in fused.canonical_text and "Bob is 32" in fused.canonical_text
    assert len(llm.calls) == 3
    assert fused.audit_metadata["fusion"]["naturalness"]["status"] == "PASS"
    assert fused.audit_metadata["fusion"]["fact_review"]["status"] == "PASS"
    assert fused.gold_answer == {"age": 31}


def test_llm_fusion_uses_code_decided_record_order_without_role_labels():
    pair, _, context = fixture()
    llm = FakeLLM(passages=[
        "Bob is 32 years old and lives in Lyon.",
        "Alice is 31 years old and lives in Paris.",
    ])

    fused = LLMFusion(llm, random_seed=1).fuse(pair, context)

    render_system, render_payload = llm.calls[0]
    assert render_payload["records"][0]["name"] == "Bob"
    assert render_payload["records"][1]["name"] == "Alice"
    assert "Do not reorder the records" in render_system
    assert "target" not in render_system.lower()
    assert "context" not in render_system.lower()
    assert fused.gold_answer == pair.gold_answer


def test_discourse_fusion_preserves_order_grounding_and_reports_structure():
    pair, _, context = fixture()
    text = ("Bob is 32 years old and lives in Lyon, while Alice is 31 years old "
            "and lives in Paris.")
    llm = FakeLLM()
    llm.responses[0] = {
        "text": text,
        "record_evidence": [
            ["Bob is 32 years old and lives in Lyon"],
            ["Alice is 31 years old and lives in Paris"],
        ],
    }
    fused = LLMFusion(llm, random_seed=1, rendering_mode="discourse_fusion").fuse(pair, context)
    render_system, render_payload = llm.calls[0]
    serialized = json.dumps(render_payload).lower()
    assert render_payload["records"][0]["name"] == "Bob"
    assert all(marker not in serialized for marker in ("target", "gold", "distractor", "negative"))
    assert all(marker not in render_system.lower() for marker in ("target", "gold", "context", "distractor", "negative"))
    audit = fused.audit_metadata["fusion"]
    assert audit["rendering"] == "discourse_fusion"
    assert audit["fusion_method"] == "discourse_fusion"
    assert audit["fact_review"]["status"] == "PASS"
    assert audit["discourse_diagnostics"]["shared_sentence_count"] == 1
    assert audit["discourse_diagnostics"]["comparison_marker_detected"]
    assert not audit["discourse_diagnostics"]["one_record_one_sentence_detected"]
    assert fused.gold_answer == pair.gold_answer and fused.gold_lineage == pair.gold_lineage


def test_discourse_warns_on_changed_first_mention_but_rejects_invalid_fact():
    pair, _, context = fixture()
    reversed_llm = FakeLLM()
    reversed_llm.responses[0] = {
        "text": "Alice is 31 and lives in Paris, while Bob is 32 and lives in Lyon.",
        "record_evidence": [["Bob is 32 and lives in Lyon"], ["Alice is 31 and lives in Paris"]],
    }
    fused = LLMFusion(reversed_llm, random_seed=1, rendering_mode="discourse_fusion").fuse(pair, context)
    assert fused.audit_metadata["fusion"]["warnings"] == ["FIRST_MENTION_ORDER_CHANGED"]
    assert len(reversed_llm.calls) == 3

    invalid_llm = FakeLLM()
    invalid_llm.responses[0] = {
        "text": "Bob is 32 and lives in Paris, while Alice is 31 and lives in Lyon.",
        "record_evidence": [["Bob is 32 and lives in Paris"], ["Alice is 31 and lives in Lyon"]],
    }
    with pytest.raises(ValueError, match="FIELD_EVIDENCE"):
        LLMFusion(invalid_llm, random_seed=1, rendering_mode="discourse_fusion").fuse(pair, context)


def test_recordwise_mode_and_structured_code_remain_distinct():
    pair, _, context = fixture()
    recordwise = LLMFusion(FakeLLM(), rendering_mode="recordwise_natural").generate(pair, context)
    structured = StructuredCodeFusion().generate(pair, context)
    assert recordwise.fusion_method == "recordwise_natural"
    assert structured.fusion_method == "structured_code"
    assert recordwise.source_lineage == structured.source_lineage


def test_discourse_workflow_keeps_negative_builder_behavior():
    from reverseie.application import PostFusionWorkflow
    from reverseie.supervision import NegativeBuilder
    pair, _, context = fixture()
    llm = FakeLLM()
    llm.responses[0] = {
        "text": "Alice is 31 and lives in Paris, while Bob is 32 and lives in Lyon.",
        "record_evidence": [["Alice is 31 and lives in Paris"],
                            ["Bob is 32 and lives in Lyon"]],
    }
    result = PostFusionWorkflow(
        negative_builder=NegativeBuilder(value_fields=["age"])
    , selector_policy="legacy_optional").run(pair, context, LLMFusion(llm, rendering_mode="discourse_fusion"))
    assert result.competition_pair.gold_answer == {"age": 31}
    assert result.negatives[0].output == {"age": 32}
    assert result.negatives[0].input == result.competition_pair.canonical_text


def test_discourse_diagnostics_do_not_split_decimal_values():
    from reverseie.augmentation.fusion.discourse_diagnostics import discourse_diagnostics
    rows = [{"name": "A", "price": 2.55}, {"name": "B", "price": 3.25}]
    result = discourse_diagnostics(
        "A cost 2.55, while B cost 3.25.", rows, ("name", "price"))
    assert result["sentence_count"] == 1
    assert result["shared_sentence_count"] == 1


def test_discourse_rejects_relations_unsupported_by_selected_fields():
    pair, _, context = fixture()
    llm = FakeLLM()
    llm.responses[0] = {
        "text": "Alice was shipped to Paris at age 31, while Bob was shipped to Lyon at age 32.",
        "record_evidence": [["Alice was shipped to Paris at age 31"],
                            ["Bob was shipped to Lyon at age 32"]],
    }
    with pytest.raises(ValueError, match="UNSUPPORTED_RELATION"):
        LLMFusion(llm, rendering_mode="discourse_fusion").fuse(pair, context)


@pytest.mark.parametrize("passages,review,judgment,reason", [
    (["Alice lives in Paris.", "Bob is 32 and lives in Lyon."], None, None, "FIELD_EVIDENCE"),
    (None, {"status": "FAIL", "issues": ["Added unsupported occupation."]}, None, "FACT_REVIEW"),
    (None, None, naturalness("FAIL"), "NATURALNESS"),
    (["{{Alice}} is 31 and lives in Paris.", "Bob is 32 and lives in Lyon."], None, None, "QC_FAILED"),
])
def test_llm_failures_do_not_emit_fused_pairs(passages, review, judgment, reason):
    pair, _, context = fixture()
    before = deepcopy(pair.to_dict())
    with pytest.raises(ValueError, match=reason):
        LLMFusion(FakeLLM(passages, review, judgment)).fuse(pair, context)
    assert pair.to_dict() == before


def test_same_context_shared_across_experiment_arms_and_metrics_unmeasured(tmp_path):
    pair, _, context = fixture()
    report = run_fusion_experiment([pair], {"pair1": context}, tmp_path, llm=FakeLLM(), selector_policy="legacy_optional")
    assert report["common_pair_ids"] == ["pair1"]
    assert not (tmp_path / "field_pairs.jsonl").exists()
    assert "field" not in (tmp_path / "fusion_rejections.json").read_text()
    assert set(report["groups"]) == {"baseline", "structured_code", "llm"}
    for name in report["groups"]:
        data = json.loads((tmp_path / f"{name}_pairs.jsonl").read_text(encoding="utf-8"))
        assert data["gold_answer"] == pair.gold_answer
        assert data["instruction"] == pair.instruction
        assert report["groups"][name]["metrics"]["ie_accuracy"] is None
    baseline = json.loads((tmp_path / "baseline_pairs.jsonl").read_text(encoding="utf-8"))
    assert baseline == pair.to_dict()


def test_llm_not_configured_is_not_reported_as_completed(tmp_path):
    pair, _, context = fixture()
    report = run_fusion_experiment([pair], {"pair1": context}, tmp_path, selector_policy="legacy_optional")
    assert report["groups"]["llm"]["status"] == "not_run"
    assert not (tmp_path / "llm_pairs.jsonl").exists()


def test_sorted_jsonl_schema_uses_preserved_canonical_order_for_qc():
    pair, rows, _ = fixture()
    pair.selected_canonical_fields = ["city", "age"]
    pair.surface_schema = {"city": "city", "age": "age"}
    pair.serializer = "columns_rows_json"
    pair.gold_answer = {"columns": ["city", "age"], "rows": [{"city": "Paris", "age": 31}]}
    pair.gold_lineage.insert(0, {"record_key": "r1", "canonical_field": "city", "surface_field": "city",
                               "value": "Paris", "evidence": "Paris"})
    pair = TaskPair(**json.loads(json.dumps(pair.to_dict(), sort_keys=True)))
    before = deepcopy(pair.to_dict())
    context = build_context(pair, rows, {"r1": rows[0]})
    fused = StructuredCodeFusion().fuse(pair, context)
    assert pair.to_dict() == before
    assert fused.surface_schema == pair.surface_schema
    assert list(fused.surface_schema) == ["age", "city"]
    assert fused.gold_answer == pair.gold_answer


def test_context_cannot_add_target_record():
    pair, rows, _ = fixture()
    with pytest.raises(ValueError, match="TARGET_RECORD_SET_CHANGED"):
        build_context(pair, rows, {"r1": rows[0], "r2": rows[1]})


def test_experiment_does_not_overwrite_existing_outputs(tmp_path):
    pair, _, context = fixture()
    run_fusion_experiment([pair], {pair.task_view_id: context}, tmp_path, selector_policy="legacy_optional")
    before = (tmp_path / "baseline_pairs.jsonl").read_bytes()
    with pytest.raises(ValueError, match="OUTPUT_ALREADY_EXISTS"):
        run_fusion_experiment([pair], {pair.task_view_id: context}, tmp_path, selector_policy="legacy_optional")
    assert (tmp_path / "baseline_pairs.jsonl").read_bytes() == before
