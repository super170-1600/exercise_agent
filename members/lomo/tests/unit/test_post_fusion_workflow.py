from copy import deepcopy

import pytest

from reverseie.application import PostFusionWorkflow
from reverseie.augmentation.fusion import StructuredCodeFusion, build_context
from reverseie.core.contracts import TaskPair
from reverseie.pairing.serializers import default_registry
from reverseie.supervision import NegativeBuilder, PositiveBuilder


def fixture():
    rows = [
        {"name": "A", "price": 10, "color": "red"},
        {"name": "B", "price": 20, "color": "blue"},
    ]
    schema = {key: key for key in rows[0]}
    pair = TaskPair(
        task_view_id="base1",
        group_id="g1",
        source_id="s1",
        domain="retail",
        language="en",
        instruction_language="en",
        canonical_text="A has price 10 and color red.",
        header_type="fixed_header",
        selected_canonical_fields=list(schema),
        surface_schema=schema,
        instruction="Extract name, price and color for A as JSON.",
        serializer="direct_json_object",
        gold_answer=default_registry.serialize(
            "direct_json_object", schema, [rows[0]]
        ),
        gold_lineage=[
            {
                "record_key": "target",
                "canonical_field": key,
                "surface_field": key,
                "value": value,
                "evidence": str(value),
            }
            for key, value in rows[0].items()
        ],
    )
    context = build_context(
        pair,
        rows,
        {"target": rows[0]},
        scenario="row_competition",
        entity_fields=["name"],
    )
    return pair, context


def negative_builder():
    return NegativeBuilder(
        value_fields=["price"],
        entity_fields=["name"],
        binding_fields=["color"],
        schema_confusions={"price": "cost"},
    )


def test_workflow_matches_direct_post_fusion_execution():
    pair, context = fixture()
    pair_before = deepcopy(pair.to_dict())
    context_before = deepcopy(context.to_dict())

    expected_sample = StructuredCodeFusion().generate(pair, context)
    expected_positive = PositiveBuilder().build(expected_sample, pair)
    expected_negatives = negative_builder().build(
        expected_sample, expected_positive
    )

    actual = PostFusionWorkflow(
        negative_builder=negative_builder()
    , selector_policy="legacy_optional").run(pair, context, StructuredCodeFusion())

    assert actual.fusion_sample.to_dict() == expected_sample.to_dict()
    assert actual.competition_pair.to_dict() == expected_positive.to_dict()
    assert [item.to_dict() for item in actual.negatives] == [
        item.to_dict() for item in expected_negatives
    ]
    assert pair.to_dict() == pair_before
    assert context.to_dict() == context_before


def test_workflow_leaves_rejection_handling_to_its_caller():
    pair, context = fixture()

    class FailingStrategy:
        def generate(self, pair, context):
            raise ValueError("UNCHANGED_REJECTION_REASON")

    with pytest.raises(ValueError, match="UNCHANGED_REJECTION_REASON"):
        PostFusionWorkflow(selector_policy="legacy_optional").run(pair, context, FailingStrategy())
