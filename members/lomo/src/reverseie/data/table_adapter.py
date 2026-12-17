from __future__ import annotations

import csv
import ast
import hashlib
import json
import random
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable

from reverseie.core import SourceItem
from reverseie.data.diversity import schema_fingerprint


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _rows(path: Path, spec: dict[str, Any]) -> Iterable[tuple[int, dict[str, Any]]]:
    suffix = spec.get("format", path.suffix.lstrip(".")).casefold()
    encoding = spec.get("encoding", "utf-8-sig")
    if suffix in {"csv", "tsv"}:
        delimiter = spec.get("delimiter", "\t" if suffix == "tsv" else ",")
        with path.open(encoding=encoding, newline="") as handle:
            yield from enumerate(csv.DictReader(handle, delimiter=delimiter), 2)
        return
    if suffix == "jsonl":
        for line_number, line in enumerate(path.read_text(encoding=encoding).splitlines(), 1):
            if line.strip():
                yield line_number, json.loads(line)
        return
    if suffix == "json":
        payload = json.loads(path.read_text(encoding=encoding))
        values = payload.get(spec.get("records_key", "records"), []) if isinstance(payload, dict) else payload
        if not isinstance(values, list):
            raise RuntimeError("SOURCE_TABLE_JSON_RECORDS_NOT_LIST")
        yield from enumerate(values, 1)
        return
    if suffix in {"xlsx", "xlsm"}:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise RuntimeError("SOURCE_XLSX_DEPENDENCY_MISSING") from exc
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            sheet = workbook[spec.get("sheet")] if spec.get("sheet") else workbook.active
            iterator = sheet.iter_rows(values_only=True)
            headers = [str(value) if value is not None else "" for value in next(iterator)]
            for row_number, values in enumerate(iterator, 2):
                yield row_number, dict(zip(headers, values))
        finally:
            workbook.close()
        return
    raise RuntimeError(f"SOURCE_TABLE_FORMAT_UNSUPPORTED:{suffix}")


def _convert(value: Any, kind: str | None) -> Any:
    if value is None or kind in {None, "string"}:
        return None if value is None else str(value)
    if kind == "integer":
        try:
            number = Decimal(str(value).replace(",", "").strip())
        except InvalidOperation as exc:
            raise RuntimeError("SOURCE_TABLE_INTEGER_INVALID") from exc
        if number != number.to_integral_value():
            raise RuntimeError("SOURCE_TABLE_INTEGER_INVALID")
        return int(number)
    if kind == "number":
        try:
            return float(str(value).replace(",", "").strip())
        except ValueError as exc:
            raise RuntimeError("SOURCE_TABLE_NUMBER_INVALID") from exc
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        normalized = str(value).strip().casefold()
        if normalized in {"1", "true", "yes", "y"}:
            return True
        if normalized in {"0", "false", "no", "n"}:
            return False
        raise RuntimeError("SOURCE_TABLE_BOOLEAN_INVALID")
    return value


def _transform(value: Any, rule: Any) -> Any:
    if not rule:
        return value
    name = rule if isinstance(rule, str) else rule.get("name")
    if name == "strip_quotes":
        return str(value).strip().strip("'\"")
    if name == "python_list_join":
        try:
            parsed = ast.literal_eval(str(value))
        except (ValueError, SyntaxError) as exc:
            raise RuntimeError("SOURCE_TABLE_LIST_LITERAL_INVALID") from exc
        if not isinstance(parsed, (list, tuple)):
            raise RuntimeError("SOURCE_TABLE_LIST_LITERAL_INVALID")
        return ", ".join(str(item) for item in parsed)
    if name == "round":
        digits = int(rule.get("digits", 2))
        return round(float(str(value).replace(",", "").strip()), digits)
    raise RuntimeError(f"SOURCE_TABLE_TRANSFORM_UNSUPPORTED:{name}")


def _selected_rows(
    path: Path, spec: dict[str, Any]
) -> Iterable[tuple[int, dict[str, Any]]]:
    excluded = spec.get("exclude_rows") or {}

    def eligible(row: dict[str, Any]) -> bool:
        return not any(
            str(row.get(column)) in {str(item) for item in values}
            for column, values in excluded.items()
        )

    limit = spec.get("limit")
    sample_seed = spec.get("sample_seed")
    if not limit or sample_seed is None:
        emitted = 0
        for row in _rows(path, spec):
            if not eligible(row[1]):
                continue
            yield row
            emitted += 1
            if limit and emitted >= int(limit):
                break
        return

    rows = [row for row in _rows(path, spec) if eligible(row[1])]
    count = min(int(limit), len(rows))
    selected = random.Random(int(sample_seed)).sample(rows, count)
    yield from sorted(selected, key=lambda item: item[0])


def load_table_sources(spec: dict[str, Any], base_dir: Path) -> list[SourceItem]:
    raw_path = Path(spec["path"])
    path = raw_path if raw_path.is_absolute() else (base_dir / raw_path).resolve()
    if not path.exists():
        raise RuntimeError(f"SOURCE_TABLE_NOT_FOUND:{path}")
    file_hash = _sha256_bytes(path.read_bytes())
    dataset = spec.get("dataset_id", path.stem)
    source_family = spec.get("source_family", dataset)
    split = spec.get("split")
    sample_seed = spec.get("sample_seed")
    fingerprint = schema_fingerprint(spec)
    configured_fingerprint = spec.get("schema_fingerprint")
    if configured_fingerprint and configured_fingerprint != fingerprint:
        raise RuntimeError(f"SOURCE_SCHEMA_FINGERPRINT_MISMATCH:{dataset}")
    field_map = spec.get("field_map") or {}
    if not field_map:
        raise RuntimeError("SOURCE_TABLE_FIELD_MAP_REQUIRED")
    types = spec.get("types") or {}
    missing_values = {str(item) for item in spec.get("missing_values", [])}
    output = []
    for row_number, raw in _selected_rows(path, spec):
        row_id = str(raw.get(spec.get("id_column"), row_number))
        record = {}; normalization_fields=[]
        for canonical_field, source_column in field_map.items():
            raw_value = raw.get(source_column); value = raw_value; reasons=[]
            if value is not None and str(value).strip() in missing_values:
                value = None
                reasons.append("MISSING_VALUE_MAP")
            value_map = (spec.get("value_maps") or {}).get(canonical_field, {})
            if str(value) in value_map:
                value = value_map[str(value)];reasons.append("VALUE_MAP")
            transform=(spec.get("transforms") or {}).get(canonical_field)
            if transform:
                value = _transform(value, transform);reasons.append("CONFIGURED_TRANSFORM")
            if value in (None, "") and canonical_field in set(spec.get("required_fields", [])):
                raise RuntimeError(f"SOURCE_TABLE_REQUIRED_VALUE_MISSING:{canonical_field}:{row_number}")
            if value not in (None, ""):
                converted=_convert(value, types.get(canonical_field));record[canonical_field] = converted
                if converted != value: reasons.append("TYPE_CONVERSION")
                normalization_fields.append({"field_name":canonical_field,"source_column":source_column,"raw_value":raw_value,"normalized_value":converted,"semantic_type":types.get(canonical_field),"normalization_changed":raw_value != converted,"normalization_reason":"+".join(reasons) if reasons else "UNCHANGED"})
        if not record:
            continue
        record_key = str(raw.get(spec.get("record_key_column"), row_id))
        record["_record_key"] = record_key
        raw_hash = _sha256_bytes(json.dumps(raw, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))
        source_id = "src_" + _sha256_bytes(f"{dataset}:{row_number}:{row_id}:{raw_hash}".encode("utf-8"))[:32]
        output.append(SourceItem(source_id, spec["domain"], spec.get("language", "en"), [record], {
            "source_dataset": dataset,
            "source_family": source_family,
            "schema_fingerprint": fingerprint,
            "split": split,
            "sample_seed": sample_seed,
            "source_path": str(path),
            "source_file_sha256": file_hash,
            "source_row_number": row_number,
            "source_row_id": row_id,
            "raw_source_hash": raw_hash,
            "field_map": field_map,
            "license": spec.get("license") or (spec.get("metadata") or {}).get("license"),
            "version": spec.get("version") or (spec.get("metadata") or {}).get("version"),
            "downloaded_at": spec.get("downloaded_at") or (spec.get("metadata") or {}).get("downloaded_at"),
            "source_metadata": spec.get("metadata", {}),
            "configured_transforms": spec.get("transforms", {}),
            "normalization_fields": normalization_fields,
        }))
    return output


def load_configured_sources(config: dict[str, Any] | None, base_dir: Path) -> list[SourceItem]:
    if not config:
        return []
    datasets = config.get("datasets") or []
    output = []
    for spec in datasets:
        if spec.get("enabled", True) is False:
            continue
        output.extend(load_table_sources(spec, base_dir))
    return output
