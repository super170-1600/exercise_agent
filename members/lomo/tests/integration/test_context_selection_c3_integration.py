from copy import deepcopy

from reverseie.application import PostFusionWorkflow
from reverseie.augmentation.fusion import StructuredCodeFusion, build_context
from reverseie.core import TaskPair
from reverseie.pairing.serializers import default_registry
from reverseie.task import TaskSpecification, scope_instruction


def fixture():
    rows = [
        {"invoice": "A", "stock": "X", "customer": "C1", "price": 10},
        {"invoice": "A", "stock": "Y", "customer": "C1", "price": 11},
        {"invoice": "B", "stock": "X", "customer": "C2", "price": 12},
        {"invoice": "B", "stock": "Z", "customer": "C1", "price": 13},
    ]
    schema = {key: key for key in rows[0]}
    spec = TaskSpecification("single_target", ["target"], {"invoice": "A", "stock": "X"},
                             list(schema), "target",
                             {"serializer": "direct_json_object", "schema": schema})
    pair = TaskPair(
        "c3-pair", "c3-group", "c3-source", "generic", "en", "en",
        "invoice A stock X customer C1 price 10", "fixed_header", list(schema), schema,
        scope_instruction("Extract invoice, stock, customer and price as JSON.", spec, "en"),
        "direct_json_object", default_registry.serialize("direct_json_object", schema, [rows[0]]),
        [{"record_key": "target", "canonical_field": key, "surface_field": key,
          "value": value, "evidence": str(value)} for key, value in rows[0].items()],
        audit_metadata={"task_spec": spec.to_dict(), "instruction_variant": 0},
    )
    return pair, rows


def test_build_context_recomputes_selector_and_preserves_gold_lineage_and_c1():
    pair, rows = fixture()
    before_pair, before_rows = deepcopy(pair.to_dict()), deepcopy(rows)
    context = build_context(
        pair, rows, {"target": rows[0]}, scenario="row_competition", count=2,
        competition_profile="cross_selector_overlap", random_seed=9)
    metadata = context.source_lineage["competition"]
    assert metadata["actual_profile"] == "cross_selector_overlap"
    assert metadata["minimal_unique_selector_size"] == 2
    assert len(metadata["selection_spec"]["constraints"]) == 2
    assert context.source_lineage["source_row_indices"][0] == 0
    assert set(context.source_lineage["source_row_indices"][1:]) == {1, 2}
    assert all(row in rows for row in context.context_records)
    assert pair.to_dict() == before_pair and rows == before_rows

    result = PostFusionWorkflow(selector_policy="reduced_selector").run(
        pair, context, StructuredCodeFusion(random_seed=2))
    assert len(result.competition_pair.audit_metadata["selection_spec"]["constraints"]) == 2
    assert result.competition_pair.gold_answer == pair.gold_answer
    assert result.competition_pair.gold_lineage == pair.gold_lineage
    assert context.record_order(pair.task_view_id, 2) == context.record_order(pair.task_view_id, 2)
    assert sorted(context.record_order(pair.task_view_id, 2)) == [0, 1, 2]


def test_build_context_seed_is_reproducible_and_random_profile_is_compatible():
    pair, rows = fixture()
    first = build_context(pair, rows, {"target": rows[0]}, scenario="row_competition",
                          competition_profile="cross_selector_overlap", random_seed=31)
    second = build_context(pair, rows, {"target": rows[0]}, scenario="row_competition",
        competition_profile="cross_selector_overlap", random_seed=31)
    assert first.to_dict() == second.to_dict()
    baseline = build_context(pair, rows, {"target": rows[0]}, scenario="row_competition")
    explicit = build_context(pair, rows, {"target": rows[0]}, scenario="row_competition",
                             competition_profile="random")
    assert baseline.to_dict() == explicit.to_dict()
