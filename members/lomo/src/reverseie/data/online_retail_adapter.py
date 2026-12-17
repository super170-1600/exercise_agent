"""Invoice-level adapter for the UCI Online Retail transaction CSV."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from reverseie.core import DataError


@dataclass(frozen=True)
class RetailProduct:
    """One original invoice line; repeated stock codes remain separate lines."""

    stock_code: str
    description: str
    quantity: int
    unit_price: str
    invoice_date: str
    country: str
    source_line_number: int


@dataclass(frozen=True)
class MultiRowSourceItem:
    """One invoice containing every retained original transaction row."""

    source_id: str
    schema_type: str
    invoice_id: str
    customer_id: str | None
    product_list: list[RetailProduct]
    product_count: int
    distinct_product_count: int
    grouping_rule: dict[str, Any]
    source_lineage: dict[str, Any] = field(default_factory=dict)


_REQUIRED_COLUMNS = {
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_quantity(value: str, line_number: int) -> int:
    try:
        parsed = Decimal(value.strip())
    except InvalidOperation as exc:
        raise DataError(f"ONLINE_RETAIL_QUANTITY_INVALID:{line_number}") from exc
    if parsed != parsed.to_integral_value():
        raise DataError(f"ONLINE_RETAIL_QUANTITY_INVALID:{line_number}")
    return int(parsed)


def load_online_retail_invoices(
    path: str | Path,
    *,
    min_products: int = 2,
    max_products: int = 20,
) -> list[MultiRowSourceItem]:
    """Group a transaction CSV by ``InvoiceNo`` into bounded multi-row items."""

    if min_products < 1 or max_products < min_products:
        raise ValueError("ONLINE_RETAIL_PRODUCT_LIMITS_INVALID")
    source_path = Path(path).resolve()
    if not source_path.is_file():
        raise DataError(f"ONLINE_RETAIL_FILE_NOT_FOUND:{source_path}")
    file_hash = _file_sha256(source_path)
    groups: dict[str, list[tuple[int, dict[str, str]]]] = {}
    try:
        handle = source_path.open(encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise DataError(f"ONLINE_RETAIL_FILE_READ_FAILED:{source_path}") from exc
    with handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not _REQUIRED_COLUMNS <= set(reader.fieldnames):
            raise DataError("ONLINE_RETAIL_REQUIRED_COLUMNS_MISSING")
        for line_number, row in enumerate(reader, 2):
            invoice_id = (row.get("InvoiceNo") or "").strip()
            if not invoice_id:
                raise DataError(f"ONLINE_RETAIL_INVOICE_ID_MISSING:{line_number}")
            groups.setdefault(invoice_id, []).append((line_number, dict(row)))

    grouping_rule = {
        "group_by": "InvoiceNo",
        "product_count_basis": "original_csv_rows",
        "minimum_product_count_inclusive": min_products,
        "maximum_product_count_inclusive": max_products,
        "preserve_duplicate_stock_codes": True,
    }
    output = []
    for invoice_id, rows in groups.items():
        product_count = len(rows)
        if product_count < min_products or product_count > max_products:
            continue
        customer_values = {
            row["CustomerID"].strip()
            for _, row in rows
            if row["CustomerID"].strip()
        }
        if len(customer_values) > 1:
            raise DataError(f"ONLINE_RETAIL_CUSTOMER_CONFLICT:{invoice_id}")
        customer_id = next(iter(customer_values), None)
        products = [
            RetailProduct(
                stock_code=row["StockCode"].strip(),
                description=row["Description"].strip(),
                quantity=_parse_quantity(row["Quantity"], line_number),
                unit_price=row["UnitPrice"].strip(),
                invoice_date=row["InvoiceDate"].strip(),
                country=row["Country"].strip(),
                source_line_number=line_number,
            )
            for line_number, row in rows
        ]
        lineage_rows = [
            {
                "source_line_number": line_number,
                "raw_row": row,
                "raw_row_sha256": hashlib.sha256(
                    json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf-8")
                ).hexdigest(),
            }
            for line_number, row in rows
        ]
        identity = json.dumps(
            [invoice_id, [entry["raw_row_sha256"] for entry in lineage_rows]],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        source_id = "online_retail_" + hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()[:32]
        output.append(
            MultiRowSourceItem(
                source_id=source_id,
                schema_type="multi_row_transaction",
                invoice_id=invoice_id,
                customer_id=customer_id,
                product_list=products,
                product_count=product_count,
                distinct_product_count=len({product.stock_code for product in products}),
                grouping_rule=dict(grouping_rule),
                source_lineage={
                    "dataset": "UCI Online Retail",
                    "source_path": str(source_path),
                    "source_file_sha256": file_hash,
                    "invoice_id": invoice_id,
                    "rows": lineage_rows,
                },
            )
        )
    return output


__all__ = ["MultiRowSourceItem", "RetailProduct", "load_online_retail_invoices"]
