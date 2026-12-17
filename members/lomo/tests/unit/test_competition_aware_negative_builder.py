from copy import deepcopy

from reverseie.core import TaskPair
from reverseie.core.contracts import FusionSample
from reverseie.supervision import (
    CompetitionAwareNegativeBuilder,
    NegativeBuilder,
    PositiveBuilder,
)


def fixture(competition=None, include_competition_in_text=True):
    target = {"product": "WHITE METAL LANTERN", "stock_code": "71053", "quantity": 6}
    competition = competition or {
        "product": "KNITTED UNION FLAG HOT WATER BOTTLE",
        "stock_code": "84029G", "quantity": 4, "_record_key": "c1",
    }
    schema = {key: key for key in target}
    pair = TaskPair(
        task_view_id="p1", group_id="g1", source_id="s1", domain="retail",
        language="en", instruction_language="en",
        canonical_text="WHITE METAL LANTERN 71053 quantity 6.",
        header_type="fixed_header", selected_canonical_fields=list(schema),
        surface_schema=schema,
        instruction="Extract product WHITE METAL LANTERN from the passage.",
        serializer="direct_json_object", gold_answer=deepcopy(target),
        gold_lineage=[
            {"record_key": "t1", "canonical_field": key, "surface_field": key,
             "value": value, "evidence": str(value)}
            for key, value in target.items()
        ],
    )
    text = "WHITE METAL LANTERN has stock code 71053 and quantity 6."
    if include_competition_in_text:
        text += (
            f" {competition['product']} has stock code {competition['stock_code']} "
            f"and quantity {competition['quantity']}."
        )
    sample = FusionSample(
        fusion_id="f1", base_task_view_id="p1", input_text=text,
        source_lineage={"target_records": {"t1": target},
                        "context_records": [competition], "provenance": {}},
        fusion_method="competition_sentence_fusion",
        fusion_scenario="row_competition", selected_fields=tuple(schema),
        metadata={},
    )
    positive = PositiveBuilder().build(sample, pair)
    return pair, sample, positive


def test_candidate_replacement_and_binding_corruption_are_grounded():
    _, sample, positive = fixture()
    negatives = CompetitionAwareNegativeBuilder().build(sample, positive)
    by_type = {negative.error_type: negative for negative in negatives}
    replacement = by_type["competition_candidate_replacement"]
    assert replacement.output == {
        "product": "KNITTED UNION FLAG HOT WATER BOTTLE",
        "stock_code": "84029G", "quantity": 4,
    }
    binding = by_type["competition_binding_corruption"]
    assert binding.output == {
        "product": "WHITE METAL LANTERN", "stock_code": "84029G", "quantity": 6,
    }
    assert all(n.changes[0]["source"] == "competition_record" for n in negatives)
    assert all(n.changes[0]["validation_result"]["valid"] for n in negatives)


def test_missing_competition_value_cannot_generate_replacement():
    _, sample, positive = fixture(include_competition_in_text=False)
    assert CompetitionAwareNegativeBuilder().build(sample, positive) == []


def test_gold_equivalent_negative_is_not_emitted():
    _, sample, positive = fixture({
        "product": "WHITE METAL LANTERN", "stock_code": "71053",
        "quantity": 6, "_record_key": "same",
    })
    assert all(
        negative.output != positive.gold_answer
        for negative in CompetitionAwareNegativeBuilder().build(sample, positive)
    )


def test_target_omission_preserves_schema_and_is_valid():
    _, sample, positive = fixture()
    negatives = CompetitionAwareNegativeBuilder().build(sample, positive)
    omission = next(
        item for item in negatives
        if item.error_type == "competition_target_omission"
    )
    assert set(omission.output) == set(positive.gold_answer)
    omitted_field = omission.changes[0]["corrupted_fields"][0]
    assert omission.output[omitted_field] is None
    assert omission.changes[0]["replacement_values"] == {}
    assert omission.changes[0]["validation_result"]["valid"] is True


def test_fusion_gold_lineage_and_positive_builder_are_unchanged():
    pair, sample, positive = fixture()
    before = (deepcopy(pair.to_dict()), deepcopy(sample.to_dict()), deepcopy(positive.to_dict()))
    CompetitionAwareNegativeBuilder().build(sample, positive)
    assert (pair.to_dict(), sample.to_dict(), positive.to_dict()) == before
    existing = NegativeBuilder(value_fields=["quantity"]).build(sample, positive)
    rebuilt = PositiveBuilder().build(sample, pair)
    assert rebuilt.gold_answer == pair.gold_answer
    assert existing and existing[0].input == sample.input_text
