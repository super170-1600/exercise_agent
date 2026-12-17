"""Independent deterministic TaskPair generation for invoice-level retail data."""

from __future__ import annotations

import hashlib
import json
import random

from reverseie.core import TaskPair
from reverseie.data.online_retail_adapter import MultiRowSourceItem, RetailProduct


def _stable_id(prefix: str, *values: object) -> str:
    payload = json.dumps(values, ensure_ascii=False, sort_keys=True)
    return prefix + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _product(product: RetailProduct) -> dict:
    return {
        "stock_code": product.stock_code,
        "description": product.description,
        "quantity": product.quantity,
        "unit_price": product.unit_price,
        "invoice_date": product.invoice_date,
        "country": product.country,
        "source_line_number": product.source_line_number,
    }


def _render_product(position: int, product: RetailProduct) -> str:
    return (
        f"{position}. Stock code {product.stock_code}: {product.description}; "
        f"quantity {product.quantity}; unit price {product.unit_price}; "
        f"invoice date {product.invoice_date}; country {product.country}."
    )


def _invoice_text(source: MultiRowSourceItem) -> tuple[str, list[str]]:
    lines = [
        _render_product(position, product)
        for position, product in enumerate(source.product_list, 1)
    ]
    customer = source.customer_id if source.customer_id is not None else "unknown"
    return (
        f"Invoice {source.invoice_id} belongs to customer {customer} and contains "
        f"{source.product_count} product rows in source order:\n" + "\n".join(lines),
        lines,
    )


def _raw_lineage(source: MultiRowSourceItem) -> dict[int, dict]:
    return {
        row["source_line_number"]: row
        for row in source.source_lineage["rows"]
    }


def _product_lineage(
    source: MultiRowSourceItem,
    products: list[RetailProduct],
    evidence_lines: list[str],
) -> list[dict]:
    raw = _raw_lineage(source)
    return [
        {
            "record_key": f"{source.invoice_id}:{product.source_line_number}",
            "canonical_field": "product",
            "source_value": _product(product),
            "evidence": evidence,
            "invoice_source_id": source.source_id,
            "source_line_number": product.source_line_number,
            "raw_source_row": raw[product.source_line_number]["raw_row"],
            "raw_row_sha256": raw[product.source_line_number]["raw_row_sha256"],
        }
        for product, evidence in zip(products, evidence_lines)
    ]


def _provenance(source: MultiRowSourceItem) -> dict:
    return {
        "invoice_source_id": source.source_id,
        "invoice_id": source.invoice_id,
        "customer_id": source.customer_id,
        "product_list": [_product(product) for product in source.product_list],
        "product_count": source.product_count,
        "distinct_product_count": source.distinct_product_count,
        "grouping_rule": source.grouping_rule,
        "source_lineage": source.source_lineage,
    }


class OnlineRetailTaskGenerator:
    """PoC generator isolated from the existing Base/Fusion generators."""

    def __init__(self, sources: list[MultiRowSourceItem], seed: int = 42):
        if len(sources) < 10:
            raise ValueError("ONLINE_RETAIL_SOURCE_POOL_TOO_SMALL")
        self.sources = list(sources)
        self._rng = random.Random(seed)

    def _take(self, count: int) -> list[MultiRowSourceItem]:
        if count > len(self.sources):
            raise ValueError("ONLINE_RETAIL_SAMPLE_COUNT_EXCEEDS_POOL")
        return self._rng.sample(self.sources, count)

    def _pair(
        self,
        kind: str,
        source: MultiRowSourceItem,
        instruction: str,
        canonical_text: str,
        gold_answer: dict,
        gold_lineage: list[dict],
        selected_line_number: int | None = None,
    ) -> TaskPair:
        identity = [source.source_id, selected_line_number]
        return TaskPair(
            task_view_id=_stable_id("retail_tv_", kind, identity, instruction),
            group_id=_stable_id("retail_grp_", source.source_id),
            source_id=_stable_id("retail_src_", kind, identity),
            domain="online_retail_invoice",
            language="en",
            instruction_language="en",
            canonical_text=canonical_text,
            header_type="invoice_products_header",
            selected_canonical_fields=["invoice_id", "customer_id", "products"],
            surface_schema={
                "invoice_id": "invoice_id",
                "customer_id": "customer_id",
                "products": "products",
            },
            instruction=instruction,
            serializer="json",
            gold_answer=gold_answer,
            gold_lineage=gold_lineage,
            audit_metadata={
                "schema_type": "multi_row_transaction" if kind == "multirow" else "flat_transaction_row",
                "task_kind": kind,
                "online_retail_provenance": {
                    **_provenance(source),
                    "selected_line_number": selected_line_number,
                },
            },
        )

    def generate_multirow(self, count: int) -> list[TaskPair]:
        output = []
        for source in self._take(count):
            text, lines = _invoice_text(source)
            products = [_product(product) for product in source.product_list]
            output.append(
                self._pair(
                    "multirow",
                    source,
                    "Extract the invoice ID, customer ID, and every product row in source order.",
                    text,
                    {
                        "invoice_id": source.invoice_id,
                        "customer_id": source.customer_id,
                        "products": products,
                    },
                    _product_lineage(source, source.product_list, lines),
                )
            )
        return output

    def generate_base(self, count: int) -> list[TaskPair]:
        output = []
        for source in self._take(count):
            selected_index = self._rng.randrange(len(source.product_list))
            product = source.product_list[selected_index]
            line = _render_product(1, product)
            customer = source.customer_id if source.customer_id is not None else "unknown"
            text = (
                f"Invoice {source.invoice_id} belongs to customer {customer}.\n{line}"
            )
            output.append(
                self._pair(
                    "base",
                    source,
                    "Extract the invoice ID, customer ID, and the displayed product row.",
                    text,
                    {
                        "invoice_id": source.invoice_id,
                        "customer_id": source.customer_id,
                        "products": [_product(product)],
                    },
                    _product_lineage(source, [product], [line]),
                    selected_line_number=product.source_line_number,
                )
            )
        return output

    def generate_poc(self) -> list[TaskPair]:
        return [*self.generate_multirow(10), *self.generate_base(5)]


__all__ = ["OnlineRetailTaskGenerator"]
