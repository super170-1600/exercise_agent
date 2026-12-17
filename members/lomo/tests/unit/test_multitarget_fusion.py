from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from reverseie.application import PostFusionWorkflow
from reverseie.augmentation.fusion import (
    FieldFusion, StructuredCodeFusion, LLMFusion, build_context, build_fusion_task,
)
from reverseie.core import TaskPair
from reverseie.core.contracts.selection import SelectionSpec, full_selection
from reverseie.pairing.serializers import default_registry
from reverseie.pairing.selectors.rendering import validate_pair_selection
from reverseie.supervision import NegativeBuilder, PositiveBuilder
from reverseie.supervision.validation import gold_rows
from reverseie.task import TaskSpecification, scope_instruction, InstructionValidator
from test_fusion_layer import naturalness


def parents(serializer="markdown_table"):
    rows = [{"_record_key": f"r{i}", "batch": f"G{i // 2}", "item": f"SKU{i}",
             "quantity": 6 + i, "price": 2.5 + i} for i in range(6)]
    fields = ["batch", "item", "quantity", "price"]
    schema = {field: field for field in fields}
    pairs = []
    for row in rows:
        key = row["_record_key"]
        spec = TaskSpecification("single_target", [key], {k: row[k] for k in ("batch", "item")},
                                 fields, "target", {"serializer": serializer, "schema": schema})
        lineage = [{"record_key": key, "canonical_field": f, "surface_field": f,
                    "value": row[f], "evidence": str(row[f])} for f in fields]
        pairs.append(TaskPair(key, key, "source", "generic", "en", "en",
                              " ".join(str(row[f]) for f in fields), "fixed_header", fields, schema,
                              scope_instruction("Extract batch, item, quantity and price as " +
                                                ("a Markdown table." if serializer == "markdown_table" else "JSON with columns and rows."), spec, "en"),
                              serializer, default_registry.serialize(serializer, schema, [row]), lineage,
                              audit_metadata={"task_spec": spec.to_dict()}))
    return pairs, rows


def task(n=2, m=1, serializer="markdown_table", seed=0):
    pairs, rows = parents(serializer)
    pair, context = build_fusion_task(pairs, rows, {"target_count": n, "competition_count": m}, random_seed=seed)
    return pair, context, rows


class ReorderingLLM:
    config = {"mode": "live"}

    def complete(self, system, user):
        payload = json.loads(user)
        if system.startswith("Write one coherent"):
            spans = ["The batch is " + r["batch"] + ", item " + r["item"] +
                     f" has quantity {r['quantity']} at price {r['price']}" for r in payload["records"]]
            result = {"text": "; whereas ".join(reversed(spans)) + ".", "record_evidence": [[s] for s in spans]}
        elif system.startswith("Audit factual"):
            result = {"status": "PASS", "issues": []}
        else:
            result = naturalness()
        return SimpleNamespace(content=json.dumps(result))


@pytest.mark.parametrize("n,m", [(1, 2), (2, 0), (2, 1), (3, 1)])
@pytest.mark.parametrize("mode", ["field", "structured_code", "discourse_fusion"])
def test_production_workflow_all_cardinalities_and_modes(n, m, mode):
    pair, context, _ = task(n, m)
    strategy = {"field": FieldFusion, "structured_code": StructuredCodeFusion}.get(mode)
    strategy = strategy() if strategy else LLMFusion(ReorderingLLM(), rendering_mode=mode)
    before = deepcopy(pair.to_dict())
    result = PostFusionWorkflow(selector_policy="full_selector").run(pair, context, strategy)
    positive = result.competition_pair
    assert len(gold_rows(positive)[1]) == n
    assert positive.audit_metadata["pair_type"] == ("single_target" if n == 1 else "multi_target")
    assert len(result.fusion_sample.metadata["target_evidence_audit"]) == n
    assert len(result.fusion_sample.metadata["distractor_record_keys"]) == m
    assert pair.to_dict() == before
    if n > 1:
        assert result.negatives == []
        assert positive.audit_metadata["negative_generation"]["reason"] == "NEGATIVE_MULTI_TARGET_UNSUPPORTED"
        with pytest.raises(ValueError, match="NEGATIVE_MULTI_TARGET_UNSUPPORTED"):
            NegativeBuilder().build(result.fusion_sample, positive)
        assert len(positive.audit_metadata["parent_base_ids"]) == n
    if mode == "discourse_fusion":
        assert "FIRST_MENTION_ORDER_CHANGED" in result.fusion_sample.metadata["warnings"]


@pytest.mark.parametrize("serializer", ["markdown_table", "columns_rows_json"])
@pytest.mark.parametrize("mutation,reason", [
    ("missing_row", "FUSION_TARGET_COVERAGE_INCOMPLETE"),
    ("leaked_row", "FUSION_DISTRACTOR_LEAKAGE"),
    ("swapped_rows", "FUSION_TARGET_BINDING_MISMATCH"),
    ("missing_lineage", "FUSION_TARGET_COVERAGE_INCOMPLETE"),
    ("leaked_lineage", "FUSION_DISTRACTOR_LEAKAGE"),
    ("swapped_lineage", "FUSION_TARGET_BINDING_MISMATCH"),
    ("duplicate_field", "FUSION_TARGET_BINDING_MISMATCH"),
])
def test_multi_target_gold_integrity(serializer, mutation, reason):
    pair, context, _ = task(3, 1, serializer)
    schema, rows = gold_rows(pair)
    if mutation == "missing_row":
        rows.pop()
    elif mutation == "leaked_row":
        rows.append({f: context.context_records[0][f] for f in schema})
    elif mutation == "swapped_rows":
        rows[0]["quantity"], rows[1]["quantity"] = rows[1]["quantity"], rows[0]["quantity"]
    elif mutation == "missing_lineage":
        pair.gold_lineage = [f for f in pair.gold_lineage if f["record_key"] != list(context.target_records)[-1]]
    elif mutation == "leaked_lineage":
        pair.gold_lineage.append({**pair.gold_lineage[0], "record_key": context.context_records[0]["_record_key"]})
    elif mutation == "swapped_lineage":
        quantities = [f for f in pair.gold_lineage if f["canonical_field"] == "quantity"]
        quantities[0]["value"], quantities[1]["value"] = quantities[1]["value"], quantities[0]["value"]
    else:
        pair.gold_lineage.append(deepcopy(pair.gold_lineage[0]))
    pair.gold_answer = default_registry.serialize(serializer, schema, rows)
    with pytest.raises(ValueError, match=reason):
        StructuredCodeFusion().generate(pair, context)


@pytest.mark.parametrize("serializer", ["markdown_table", "columns_rows_json"])
def test_gold_row_permutation_is_accepted(serializer):
    pair, context, _ = task(3, 1, serializer)
    schema, rows = gold_rows(pair)
    pair.gold_answer = default_registry.serialize(serializer, schema, rows[::-1])
    positive = StructuredCodeFusion().fuse(pair, context)
    assert positive.gold_answer == pair.gold_answer


def test_direct_json_multiple_records_is_explicitly_blocked():
    pairs, rows = parents("direct_json_object")
    with pytest.raises(ValueError, match="FUSION_SERIALIZER_REQUIRES_SINGLE_TARGET"):
        build_fusion_task(pairs, rows, {"target_count": 2})
    pair, context = build_fusion_task(pairs, rows, {"target_count": 1})
    assert StructuredCodeFusion().fuse(pair, context).gold_answer == pairs[0].gold_answer


@pytest.mark.parametrize("mutation", ["missing_gold_value", "missing_record_span", "wrong_span_mapping"])
def test_individual_target_evidence_required(mutation):
    pair, context, _ = task()
    sample = StructuredCodeFusion().generate(pair, context)
    metadata = deepcopy(sample.metadata)
    text = sample.input_text
    if mutation == "missing_gold_value":
        text = text.replace(next(iter(context.target_records.values()))["item"], "MISSING")
    elif mutation == "missing_record_span":
        metadata["record_evidence"][0] = ["Not present"]
    else:
        metadata["record_evidence"] = metadata["record_evidence"][::-1]
    sample = replace(sample, input_text=text, metadata=metadata)
    with pytest.raises(ValueError, match="EVIDENCE"):
        PositiveBuilder().build(sample, pair)


@pytest.mark.parametrize("kind", ["duplicate_selector", "nonunique_selector", "distractor_matches"])
def test_selector_collisions_rejected_before_render(kind):
    pair, context, rows = task()
    spec = TaskSpecification.from_pair(pair)
    selectors = deepcopy(spec.target_selectors)
    keys = list(selectors)
    if kind == "duplicate_selector":
        selectors[keys[1]] = selectors[keys[0]]
        with pytest.raises(ValueError, match="SELECTOR_COLLISION"):
            replace(spec, target_selectors=selectors)
        return
    if kind == "nonunique_selector":
        selectors = {key: {"quantity": row["quantity"]} for key, row in context.target_records.items()}
        other = deepcopy(next(iter(context.target_records.values())))
        other["_record_key"] = "duplicate"
    else:
        other = deepcopy(next(iter(context.target_records.values())))
        other["_record_key"] = "duplicate"
    altered = replace(spec, target_selectors=selectors)
    pair.audit_metadata["task_spec"] = altered.to_dict()
    pair.instruction = scope_instruction("Extract a Markdown table.", altered, "en")
    with pytest.raises(ValueError, match="SELECTOR_COLLISION"):
        build_context(pair, [*rows, other], context.target_records, scenario="row_competition")


@pytest.mark.parametrize("language", ["en", "zh"])
def test_formal_selection_roundtrip_and_instruction(language):
    pair, context, _ = task(3)
    spec = TaskSpecification.from_pair(pair)
    assert TaskSpecification(**json.loads(json.dumps(spec.to_dict()))) == spec
    selection = full_selection(spec)
    restored = SelectionSpec.from_dict(json.loads(json.dumps(selection.to_dict())))
    assert restored == selection
    text = scope_instruction("Extract a Markdown table.", selection, language)
    assert InstructionValidator().validate(text, restored) == []
    assert InstructionValidator().validate(text.replace(" OR ", " AND "), restored)
    assert InstructionValidator().validate(text + ' item = "bad".', restored)
    selection.validate_targets(context.target_records, context.context_records)


@pytest.mark.parametrize("value", [0, -1, True, "2", {"min": 3, "max": 2}, {"min": 1}, {"min": 1.5, "max": 2}])
def test_invalid_target_count_configuration(value):
    pairs, rows = parents()
    with pytest.raises(ValueError, match="TARGET_COUNT_INVALID"):
        build_fusion_task(pairs, rows, {"target_count": value})


@pytest.mark.parametrize("value", [-1, True, "2", {"min": 2, "max": 1}])
def test_invalid_competition_count_configuration(value):
    pairs, rows = parents()
    with pytest.raises(ValueError, match="COMPETITION_COUNT_INVALID"):
        build_fusion_task(pairs, rows, {"competition_count": value})


def test_default_single_target_is_unchanged_and_ranges_are_reproducible():
    pairs, rows = parents()
    pair, context = build_fusion_task(pairs, rows)
    assert pair.to_dict() == pairs[0].to_dict()
    expected = build_context(pair, rows, {"r0": rows[0]}, scenario="row_competition", count=2)
    assert context == expected
    seen = set()
    for seed in range(20):
        config = {"target_count": {"min": 1, "max": 3}, "competition_count": {"min": 0, "max": 2}}
        p, c = build_fusion_task(pairs, rows, config, random_seed=seed)
        again, other = build_fusion_task(pairs, rows, config, random_seed=seed)
        assert p.to_dict() == again.to_dict() and c == other
        seen.add(len(c.target_records))
    assert seen == {1, 2, 3}


def test_target_positions_vary_for_multiple_targets():
    pair, context, _ = task(3, 1)
    orders = [context.record_order(pair.task_view_id, seed) for seed in range(30)]
    assert any(order[0] == 3 for order in orders)
    assert any(order[0] < 3 for order in orders)
    assert len(set(orders)) > 10


def test_mixed_parent_instruction_languages_are_explicitly_rejected():
    pairs, rows = parents()
    pairs[1].instruction_language = "zh"
    with pytest.raises(ValueError, match="PARENT_TASK_INCOMPATIBLE"):
        build_fusion_task(pairs[:2], rows, {"target_count": 2})


def test_competition_negative_builder_cannot_silently_use_first_target():
    from reverseie.supervision.competition_negative_builder import CompetitionAwareNegativeBuilder
    pair, context, _ = task()
    sample = StructuredCodeFusion().generate(pair, context)
    positive = PositiveBuilder().build(sample, pair)
    with pytest.raises(ValueError, match="COMPETITION_NEGATIVE_REQUIRES_SINGLE_TARGET_ROW"):
        CompetitionAwareNegativeBuilder().build(sample, positive)


@pytest.mark.parametrize("mutation", ["instruction", "selector_fields"])
def test_direct_context_execution_still_enforces_target_identity(mutation):
    pair, context, _ = task()
    if mutation == "instruction":
        pair.instruction = "Extract all records as a Markdown table."
        reason = "FUSION_INSTRUCTION_NOT_TARGET_SCOPED"
    else:
        context = replace(context, selected_fields=("quantity", "price"))
        reason = "FUSION_SELECTOR_FIELD_MISSING"
    with pytest.raises(ValueError, match=reason):
        StructuredCodeFusion().generate(pair, context)


def test_multitarget_semantic_judge_checks_every_target_without_position_assumption():
    from reverseie.quality.semantic_fusion_judge import SemanticFusionJudge
    pair, context, _ = task(3, 1)
    calls = []
    class Judge:
        def complete(self, system, user):
            calls.append(json.loads(user))
            return SimpleNamespace(content=json.dumps({
                "target_preservation": "PASS", "target_binding": "PASS",
                "competition_interference": "PASS", "unsupported_fact": False,
                "missing_target_information": False, "overall": "PASS"}))
    sources = [*context.context_records, *reversed(list(context.target_records.values()))]
    result = SemanticFusionJudge(Judge()).evaluate(sources, "passage", pair.selected_canonical_fields,
                                                   pair.audit_metadata["task_spec"])
    assert result.passed
    assert len(calls) == 3
    assert {c["target_gold"]["item"] for c in calls} == {row["item"] for row in context.target_records.values()}
    assert set(result.metadata["target_judgments"]) == set(context.target_records)


def test_semantic_validation_checks_source_binding_before_judging():
    from reverseie.augmentation.fusion.validation import FusionValidator
    pair, context, _ = task(3)
    original = StructuredCodeFusion().generate(pair, context).input_text
    facts = [f for f in pair.gold_lineage if f["canonical_field"] == "quantity"]
    facts[0]["value"], facts[1]["value"] = facts[1]["value"], facts[0]["value"]
    result = FusionValidator().semantic_validation_result(pair, original, context.records, None)
    assert result.error_codes == ("FUSION_TARGET_BINDING_MISMATCH",)


@pytest.mark.parametrize("serializer", ["markdown_table", "columns_rows_json"])
def test_identical_projected_gold_rows_preserve_target_multiplicity(serializer):
    from reverseie.supervision.target_validation import validate_target_supervision
    pair, context, _ = task(2, 0, serializer)
    pair.selected_canonical_fields = ["quantity"]
    pair.surface_schema = {"quantity": "quantity"}
    targets = deepcopy(context.target_records)
    for row in targets.values():
        row["quantity"] = 6
    pair.gold_lineage = [dict(record_key=k, canonical_field="quantity", surface_field="quantity", value=6, evidence="6") for k in targets]
    pair.gold_answer = default_registry.serialize(serializer, pair.surface_schema, [{"quantity": 6}] * 2)
    validate_target_supervision(pair, targets, [{"_record_key": "other", "quantity": 6}])
    pair.gold_answer = default_registry.serialize(serializer, pair.surface_schema, [{"quantity": 6}])
    with pytest.raises(ValueError, match="COVERAGE_INCOMPLETE"):
        validate_target_supervision(pair, targets, [])
