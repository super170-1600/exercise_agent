from __future__ import annotations

import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path

from reverseie.data.online_retail_adapter import load_online_retail_invoices


DATA_PATH = Path("data/source/tables/public/retail_transactions_uci_200.csv")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _raw_groups():
    groups = defaultdict(list)
    with DATA_PATH.open(encoding="utf-8-sig", newline="") as handle:
        for line_number, row in enumerate(csv.DictReader(handle), 2):
            groups[row["InvoiceNo"]].append((line_number, row))
    return groups


def test_random_ten_invoices_preserve_every_row_lineage_and_stable_ids():
    before = _sha256(DATA_PATH)
    items = load_online_retail_invoices(DATA_PATH)
    repeated = load_online_retail_invoices(DATA_PATH)
    raw = _raw_groups()
    sample = random.Random(42).sample(items, 10)

    assert len(items) == 18
    assert [item.source_id for item in items] == [item.source_id for item in repeated]
    for item in sample:
        rows = raw[item.invoice_id]
        assert item.schema_type == "multi_row_transaction"
        assert 2 <= item.product_count <= 20
        assert item.product_count == len(rows) == len(item.product_list)
        assert item.distinct_product_count == len({row["StockCode"] for _, row in rows})
        assert [product.stock_code for product in item.product_list] == [
            row["StockCode"] for _, row in rows
        ]
        assert [product.quantity for product in item.product_list] == [
            int(row["Quantity"]) for _, row in rows
        ]
        assert [product.source_line_number for product in item.product_list] == [
            line_number for line_number, _ in rows
        ]
        lineage = item.source_lineage["rows"]
        assert [entry["source_line_number"] for entry in lineage] == [
            line_number for line_number, _ in rows
        ]
        assert [entry["raw_row"] for entry in lineage] == [row for _, row in rows]
        assert item.grouping_rule["group_by"] == "InvoiceNo"
        assert item.grouping_rule["preserve_duplicate_stock_codes"] is True
    assert _sha256(DATA_PATH) == before


def test_small_and_oversized_invoice_groups_are_filtered_without_row_mutation():
    raw = _raw_groups()
    items = load_online_retail_invoices(DATA_PATH, min_products=2, max_products=20)
    retained = {item.invoice_id for item in items}

    assert all((2 <= len(rows) <= 20) == (invoice_id in retained)
               for invoice_id, rows in raw.items())
    assert "536381" not in retained
    assert len(raw["536381"]) == 35
    assert all(invoice_id not in retained for invoice_id, rows in raw.items()
               if len(rows) == 1)
