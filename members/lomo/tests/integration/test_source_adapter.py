import csv
import hashlib
import json

from openpyxl import Workbook

from reverseie.data import load_configured_sources, load_table_sources, schema_fingerprint


def test_csv_source_adapter_preserves_raw_provenance(tmp_path):
    path = tmp_path / "refunds.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row_id", "Order", "Amount", "Quantity"])
        writer.writeheader()
        writer.writerow({"row_id": "r-7", "Order": "ORD-X9", "Amount": "42.50 GBP", "Quantity": "3"})
    spec = {
        "path": str(path),
        "dataset_id": "refund_table",
        "domain": "ecommerce",
        "language": "en",
        "id_column": "row_id",
        "field_map": {"order_id": "Order", "refund_amount": "Amount", "item_quantity": "Quantity"},
        "types": {"item_quantity": "integer"},
        "required_fields": ["order_id", "refund_amount"],
    }
    source = load_table_sources(spec, tmp_path)[0]
    assert source.records == [{"order_id": "ORD-X9", "refund_amount": "42.50 GBP", "item_quantity": 3, "_record_key": "r-7"}]
    assert source.provenance["source_dataset"] == "refund_table"
    assert source.provenance["source_row_id"] == "r-7"
    assert source.provenance["source_file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert source.provenance["raw_source_hash"]
    ledger={row["field_name"]:row for row in source.provenance["normalization_fields"]}
    assert ledger["item_quantity"]["raw_value"]=="3"
    assert ledger["item_quantity"]["normalized_value"]==3
    assert ledger["item_quantity"]["normalization_changed"] is True
    assert "TYPE_CONVERSION" in ledger["item_quantity"]["normalization_reason"]


def test_json_source_adapter_uses_explicit_field_map(tmp_path):
    path = tmp_path / "records.json"
    path.write_text(json.dumps({"items": [{"pk": 9, "name": "Maya", "score": 87}]}), encoding="utf-8")
    sources = load_table_sources({
        "path": str(path),
        "format": "json",
        "records_key": "items",
        "dataset_id": "students",
        "domain": "education",
        "id_column": "pk",
        "field_map": {"student_name": "name", "attendance_rate": "score"},
        "types": {"attendance_rate": "integer"},
    }, tmp_path)
    assert sources[0].records[0]["student_name"] == "Maya"
    assert sources[0].records[0]["attendance_rate"] == 87
    assert sources[0].provenance["source_row_id"] == "9"


def test_xlsx_source_adapter_reads_named_sheet(tmp_path):
    path = tmp_path / "visits.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Visits"
    sheet.append(["visit_id", "Patient", "Temperature"])
    sheet.append(["v-1", "Aisha Khan", 37.2])
    workbook.save(path)
    source = load_table_sources({
        "path": str(path),
        "sheet": "Visits",
        "dataset_id": "visits",
        "domain": "medical",
        "id_column": "visit_id",
        "field_map": {"patient_name": "Patient", "temperature_c": "Temperature"},
        "types": {"temperature_c": "number"},
    }, tmp_path)[0]
    assert source.records[0]["patient_name"] == "Aisha Khan"
    assert source.records[0]["temperature_c"] == 37.2
    assert source.provenance["source_row_number"] == 2


def test_duplicate_rows_keep_distinct_ids_and_explicit_conversions(tmp_path):
    path=tmp_path/"duplicate.csv"
    path.write_text("amount,flag\n1,Admission\n1,Admission\nunit,skip\n",encoding="utf-8")
    sources=load_table_sources({
        "path":str(path),"dataset_id":"duplicates","domain":"test",
        "field_map":{"amount":"amount","admitted":"flag"},
        "types":{"amount":"integer","admitted":"boolean"},
        "value_maps":{"admitted":{"Admission":True}},
        "exclude_rows":{"amount":["unit"]},
        "metadata":{"license":"test-only"},
        "transforms":{"amount":{"name":"round","digits":0}},
    },tmp_path)
    assert len(sources)==2
    assert len({source.source_id for source in sources})==2
    assert all(source.records[0]["amount"]==1 for source in sources)
    assert all(source.records[0]["admitted"] is True for source in sources)
    assert sources[0].provenance["source_metadata"]=={"license":"test-only"}


def test_seeded_sampling_is_deterministic_and_not_a_prefix(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text(
        "id,value\n" + "".join(f"r-{index},{index}\n" for index in range(20)),
        encoding="utf-8",
    )
    spec = {
        "path": str(path),
        "dataset_id": "seeded_rows",
        "source_family": "seeded-family",
        "domain": "test",
        "split": "train",
        "sample_seed": 42,
        "limit": 5,
        "field_map": {"value": "value"},
        "types": {"value": "integer"},
        "license": "CC BY 4.0",
        "version": "2026-09-04",
    }

    first = load_table_sources(spec, tmp_path)
    second = load_table_sources(spec, tmp_path)

    assert [row.provenance["source_row_number"] for row in first] == [
        row.provenance["source_row_number"] for row in second
    ]
    assert [row.records[0]["value"] for row in first] != [0, 1, 2, 3, 4]
    provenance = first[0].provenance
    assert provenance["source_family"] == "seeded-family"
    assert provenance["split"] == "train"
    assert provenance["sample_seed"] == 42
    assert provenance["license"] == "CC BY 4.0"
    assert provenance["version"] == "2026-09-04"
    assert provenance["schema_fingerprint"] == schema_fingerprint(spec)


def test_missing_value_markers_are_not_converted_as_numbers(tmp_path):
    path = tmp_path / "missing.csv"
    path.write_text("id,value\na,?\nb,2\n", encoding="utf-8")
    sources = load_table_sources(
        {
            "path": str(path),
            "dataset_id": "missing-values",
            "domain": "test",
            "field_map": {"value": "value"},
            "types": {"value": "number"},
            "missing_values": ["?"],
        },
        tmp_path,
    )
    assert len(sources) == 1
    assert sources[0].records[0]["value"] == 2.0


def test_disabled_source_specs_are_skipped(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text("value\n1\n", encoding="utf-8")
    result = load_configured_sources(
        {
            "datasets": [
                {
                    "enabled": False,
                    "path": str(path),
                    "dataset_id": "disabled",
                    "domain": "test",
                    "field_map": {"value": "value"},
                }
            ]
        },
        tmp_path,
    )
    assert result == []
