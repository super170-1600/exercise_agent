from collections import Counter
from copy import deepcopy

from reverseie.application import PostFusionWorkflow
from reverseie.augmentation.fusion import StructuredCodeFusion, build_context
from reverseie.augmentation.fusion.experiment import execute_fusion_experiment
from reverseie.core.contracts import TaskPair
from reverseie.pairing.serializers import default_registry
from reverseie.supervision import NegativeBuilder


def fixture():
    rows = [
        {"name": "A", "price": 10, "color": "red"},
        {"name": "B", "price": 20, "color": "blue"},
        {"name": "C", "price": 30, "color": "green"},
    ]
    schema = {key: key for key in rows[0]}
    pair = TaskPair(
        task_view_id="ordering-base",
        group_id="ordering-group",
        source_id="ordering-source",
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
        count=2,
    )
    return pair, rows, context


def target_position(context, pair_id, seed):
    return context.record_order(pair_id, seed).index(0)


def test_target_can_occupy_every_position_and_seed_is_reproducible():
    pair, _, context = fixture()

    positions = [target_position(context, pair.task_view_id, seed) for seed in range(3)]

    assert set(positions) == {0, 1, 2}
    assert context.record_order(pair.task_view_id, 7) == context.record_order(
        pair.task_view_id, 7
    )
    assert target_position(context, pair.task_view_id, 0) != target_position(
        context, pair.task_view_id, 1
    )


def test_ordering_preserves_target_gold_lineage_and_negative_parent():
    pair, rows, context = fixture()
    pair_before = deepcopy(pair.to_dict())
    context_before = deepcopy(context.to_dict())
    builder = NegativeBuilder(value_fields=["price"])

    results = [
        PostFusionWorkflow(negative_builder=builder, selector_policy="legacy_optional").run(
            pair,
            context,
            StructuredCodeFusion(random_seed=seed),
        )
        for seed in range(3)
    ]

    assert pair.to_dict() == pair_before
    assert context.to_dict() == context_before
    assert context.target_records == {"target": rows[0]}
    assert all(result.competition_pair.gold_answer == pair.gold_answer for result in results)
    assert all(
        result.competition_pair.gold_lineage == pair.gold_lineage
        for result in results
    )
    assert all(result.fusion_sample.metadata["qc"] for result in results)
    assert all(
        negative.changes[0]["fusion_id"] == result.fusion_sample.fusion_id
        for result in results
        for negative in result.negatives
    )
    rendered_positions = [
        next(
            index
            for index, line in enumerate(result.fusion_sample.input_text.splitlines())
            if "name = A" in line
        )
        for result in results
    ]
    assert set(rendered_positions) == {0, 1, 2}


def test_target_position_distribution_has_no_fixed_position(capsys):
    _, _, context = fixture()
    distribution = Counter(
        target_position(context, f"pair-{index}", 0)
        for index in range(300)
    )

    print(
        "target_position_distribution="
        + repr(dict(sorted(distribution.items())))
    )
    assert set(distribution) == {0, 1, 2}
    assert max(distribution.values()) - min(distribution.values()) <= 40
    assert "target_position_distribution" in capsys.readouterr().out


def test_experiment_propagates_random_seed_to_production_workflow():
    pair, _, context = fixture()

    rendered_positions = []
    for seed in range(3):
        result = execute_fusion_experiment(
            [pair],
            {pair.task_view_id: context},
            random_seed=seed,
        selector_policy="legacy_optional")
        lines = result.pool[0].input_text.splitlines()
        rendered_positions.append(
            next(index for index, line in enumerate(lines) if "name = A" in line)
        )

    assert set(rendered_positions) == {0, 1, 2}
