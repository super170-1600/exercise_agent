import pytest

from reverseie.data import (
    bootstrap_mean_difference,
    contribution_report,
    cross_split_duplicate_summary,
    duplicate_summary,
    schema_fingerprint,
    task_structure_fingerprint,
    template_text,
)


def test_schema_fingerprint_ignores_source_column_names_and_field_order():
    left = {
        "field_map": {"amount": "Amount", "order_id": "Order"},
        "types": {"amount": "number"},
    }
    right = {
        "field_map": {"order_id": "order_col", "amount": "amount_col"},
        "types": {"amount": "number"},
    }
    assert schema_fingerprint(left) == schema_fingerprint(right)


def test_task_structure_fingerprint_tracks_task_form():
    base = {
        "header_type": "fixed_header",
        "serializer": "markdown_table",
        "selected_canonical_fields": ["b", "a"],
    }
    reordered = {**base, "selected_canonical_fields": ["a", "b"]}
    changed = {**base, "serializer": "direct_json_object"}
    assert task_structure_fingerprint(base) == task_structure_fingerprint(reordered)
    assert task_structure_fingerprint(base) != task_structure_fingerprint(changed)


def test_duplicate_reports_distinguish_exact_template_and_split_leakage():
    documents = [
        {
            "canonical_text": "Order A12 has amount 42 GBP.",
            "split": "train",
            "source_dataset": "orders-a",
        },
        {
            "canonical_text": "Order B98 has amount 77 GBP.",
            "split": "dev",
            "source_dataset": "orders-b",
        },
        {
            "canonical_text": "Completely different sentence.",
            "split": "test",
            "source_dataset": "other",
        },
    ]
    assert template_text(documents[0]["canonical_text"]) == template_text(
        documents[1]["canonical_text"]
    )
    assert duplicate_summary(documents)["template_duplicate_count"] == 1
    leakage = cross_split_duplicate_summary(documents)
    assert leakage["exact_cross_split_pairs"] == 0
    assert leakage["template_cross_split_pairs"] == 1


def test_contribution_and_bootstrap_are_deterministic():
    report = contribution_report(["a", "a", "b", "c"])
    assert report["maximum_ratio"] == 0.5
    assert report["effective_count"] == pytest.approx(8 / 3, abs=1e-6)
    result = bootstrap_mean_difference([10, 20, 30], [12, 22, 32])
    assert result["mean_difference"] == 2
    assert result["ci95_lower"] == 2
    assert result["ci95_upper"] == 2
