from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from reverseie.augmentation.competition_generation.implementation import (
    build_competition_plan,
    build_placeholder_map,
    build_probe_request,
    compare_competition_pair,
    extra_value_gate,
    operator_compatible,
    render_competition_pair,
    _restored_fact_gate,
)
from reverseie.augmentation.operators.placeholders import restore_placeholders, validate_placeholders


def money_parent(with_existing=False):
    table = [
        {"account": "Alice", "current_balance": "43,251 GBP"},
        {"account": "Bob", "current_balance": "39,880 GBP"},
        {"account": "Carol", "current_balance": "45,000 GBP"},
    ]
    return {
        "sample_id": "balance-smoke-001", "target": "current_balance",
        "instruction": "Extract current_balance for account Alice.",
        "gold": {"value": "43,251 GBP", "semantic_role": "current_final_balance"},
        "value_type": "money", "operator": "state_revision",
        "facts": {"previous_balance": "synthetic-looking ignored value"} if with_existing else {},
        "source_table": table, "target_row": table[0],
        "selected_schema": ["account", "current_balance"],
        "target_fields": ["current_balance"], "entity_fields": ["account"],
    }


def date_parent():
    table = [{"license": name, "issue_date": date}
             for name, date in [("Alpha", "March 8"), ("Beta", "March 7"), ("Gamma", "March 12")]]
    return {"sample_id": "license-smoke", "target": "issue_date",
            "instruction": "Extract issue_date for license Alpha.",
            "gold": {"value": "March 8", "semantic_role": "issue_date"},
            "value_type": "date", "operator": "temporal_stage",
            "source_table": table, "target_row": table[0],
            "selected_schema": ["license", "issue_date"],
            "target_fields": ["issue_date"], "entity_fields": ["license"]}


def test_competitors_come_from_source_rows_not_sibling_facts():
    plan = build_competition_plan(money_parent(True))
    assert [row.provenance for row in plan.competitors] == ["source_table", "source_table"]
    assert all(row.source_field == "current_balance" for row in plan.competitors)


def test_real_money_is_distinct_reproducible_and_unchanged():
    parent = money_parent()
    first, second = build_competition_plan(parent), build_competition_plan(parent)
    values = [row.value for row in first.competitors]
    assert values == [row.value for row in second.competitors]
    assert len(set(values + [first.gold.value])) == 3
    assert set(values) == {row["current_balance"] for row in parent["source_table"][1:]}


def test_real_dates_keep_entity_bindings_without_invented_stages():
    parent = date_parent()
    plan = build_competition_plan(parent)
    assert {row.semantic_role for row in plan.competitors} == {"issue_date"}
    assert {row.value for row in plan.competitors} == {"March 7", "March 12"}
    assert plan.metadata["competition_candidates"][0] == parent["target_row"]


def test_iso_dates_preserve_source_spelling():
    parent = date_parent()
    for row, value in zip(parent["source_table"], ["2026-08-05", "2026-08-06", "2026-08-07"]):
        row["issue_date"] = value
    parent["gold"]["value"] = "2026-08-05"
    assert {row.value for row in build_competition_plan(parent).competitors} == {"2026-08-06", "2026-08-07"}


def test_unrelated_sibling_facts_are_not_candidates():
    parent = money_parent()
    parent["facts"] = {"previous_owner_name": "99,999 GBP"}
    assert all(row.value != "99,999 GBP" for row in build_competition_plan(parent).competitors)


def test_fact_gate_ignores_numeric_prefixes():
    plan = build_competition_plan(money_parent())
    text = " ".join(row.value for row in [plan.gold, *plan.competitors]) + " 43,2510 GBP"
    assert _restored_fact_gate(text, plan)["passed"]


@pytest.mark.parametrize(
    "operator,target,expected",
    [("state_revision", "current_balance", True), ("temporal_stage", "issue_date", True), ("temporal_stage", "birth_date", False)],
)
def test_operator_compatibility(operator, target, expected):
    assert operator_compatible(operator, target) is expected


def test_unsupported_target_does_not_force_competitors():
    parent = money_parent()
    parent.update(target="customer_id", operator="state_revision")
    plan = build_competition_plan(parent)
    assert plan.plan_status == "unsupported" and plan.competitors == []


def test_competition_plan_serialization_contains_candidate_provenance():
    payload = build_competition_plan(money_parent()).to_dict()
    assert payload["plan_status"] == "ready"
    assert payload["gold"]["role"] == "gold"
    assert payload["competitors"][0]["generation_rule"]


def test_placeholder_exact_once_gate_and_restore_reuse_existing_manager():
    plan = build_competition_plan(money_parent())
    mapping = build_placeholder_map(plan)
    text = "The previous balance was [[COMP_0]], provisional was [[COMP_1]], and current is [[GOLD_0]]."
    assert validate_placeholders(text, mapping)["passed"]
    assert not validate_placeholders(text + " [[GOLD_0]]", mapping)["passed"]
    restored, spans = restore_placeholders(text, mapping)
    assert all(row.value in restored for row in [plan.gold, *plan.competitors])
    assert len(spans) == 3


def test_extra_value_gate_rejects_unregistered_number():
    plan = build_competition_plan(money_parent())
    mapping = build_placeholder_map(plan)
    text = "Values [[COMP_0]], [[COMP_1]], [[GOLD_0]], plus 99 GBP."
    assert extra_value_gate(text, mapping, "money")["passed"] is False


def test_control_and_competition_share_exact_candidate_set():
    plan = build_competition_plan(money_parent())
    pair = render_competition_pair(plan)
    request = build_probe_request(plan, pair)
    assert request["samples"][0]["candidates"] == request["samples"][1]["candidates"]
    assert pair.gate["control"]["fact"]["passed"] and pair.gate["competition"]["fact"]["passed"]


def test_llm_renderer_receives_placeholders_and_preserves_pair():
    plan = build_competition_plan(money_parent())
    seen = {}
    def complete(system, user):
        seen["user"] = user
        return SimpleNamespace(content=json.dumps({
            "control_text": "Previous balance: [[COMP_0]]. Provisional balance: [[COMP_1]]. Current final balance: [[GOLD_0]].",
            "competition_text": "Earlier, [[COMP_0]] was recorded; a provisional update put it at [[COMP_1]]. The balance now carried as final is [[GOLD_0]].",
        }))
    pair = render_competition_pair(plan, complete)
    assert "43,251 GBP" not in seen["user"]
    assert pair.rewrite_status == "llm"


def test_pairwise_delta_is_continuous_difference_only():
    control = {"P_G": .7, "P_W": .2, "M_G": .5, "H_cand": .3, "misleading": False, "status": "complete"}
    competition = {"P_G": .4, "P_W": .5, "M_G": -.1, "H_cand": .8, "misleading": True, "status": "complete"}
    result = compare_competition_pair(control, competition)
    assert result.delta_H == pytest.approx(.5)
    assert result.delta_PG == pytest.approx(-.3)
    assert result.delta_margin == pytest.approx(-.6)
