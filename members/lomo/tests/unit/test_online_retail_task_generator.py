from __future__ import annotations

from collections import Counter
from pathlib import Path

from reverseie.data.online_retail_adapter import load_online_retail_invoices
from reverseie.data.online_retail_task_generator import OnlineRetailTaskGenerator


DATA_PATH = Path("data/source/tables/public/retail_transactions_uci_200.csv")


def _sources():
    return load_online_retail_invoices(DATA_PATH, min_products=2, max_products=20)


def test_poc_preserves_multirow_values_order_lineage_and_canonical_schema():
    sources = _sources()
    by_id = {source.source_id: source for source in sources}
    pairs = OnlineRetailTaskGenerator(sources, seed=42).generate_poc()
    required = {
        "instruction", "canonical_text", "gold_answer", "gold_lineage",
        "group_id", "source_id", "task_view_id",
    }

    assert Counter(pair.audit_metadata["task_kind"] for pair in pairs) == {
        "multirow": 10, "base": 5,
    }
    assert all(required <= pair.to_dict().keys() for pair in pairs)
    for pair in pairs:
        provenance = pair.audit_metadata["online_retail_provenance"]
        source = by_id[provenance["invoice_source_id"]]
        assert provenance["grouping_rule"] == source.grouping_rule
        assert provenance["source_lineage"] == source.source_lineage
        assert provenance["product_list"] == [
            {
                "stock_code": product.stock_code,
                "description": product.description,
                "quantity": product.quantity,
                "unit_price": product.unit_price,
                "invoice_date": product.invoice_date,
                "country": product.country,
                "source_line_number": product.source_line_number,
            }
            for product in source.product_list
        ]
        if pair.audit_metadata["task_kind"] == "multirow":
            assert pair.gold_answer["products"] == provenance["product_list"]
            assert len(pair.gold_answer["products"]) == source.product_count
            assert [row["source_line_number"] for row in pair.gold_lineage] == [
                product.source_line_number for product in source.product_list
            ]
            assert all(row["raw_source_row"] for row in pair.gold_lineage)
        else:
            assert len(pair.gold_answer["products"]) == 1
            assert len(pair.gold_lineage) == 1
            assert pair.gold_answer["products"][0]["source_line_number"] == provenance[
                "selected_line_number"
            ]


def test_generated_source_and_task_ids_are_stable():
    sources = _sources()
    first = OnlineRetailTaskGenerator(sources, seed=42).generate_poc()
    second = OnlineRetailTaskGenerator(sources, seed=42).generate_poc()

    assert [pair.source_id for pair in first] == [pair.source_id for pair in second]
    assert [pair.task_view_id for pair in first] == [pair.task_view_id for pair in second]
    assert [pair.group_id for pair in first] == [pair.group_id for pair in second]
