"""Validated export primitives for isolated schema-expansion candidate pools."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from reverseie.core import TaskPair


_CANONICAL_FIELDS = {
    "instruction",
    "canonical_text",
    "gold_answer",
    "gold_lineage",
    "group_id",
    "source_id",
    "task_view_id",
}


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_candidate_pool(
    pairs: list[TaskPair],
    output_dir: str | Path,
    *,
    source: dict[str, Any],
    schema_type: str,
    generator_name: str,
    generator_version: str,
    seed: int,
    task_kind: str,
    provenance_key: str,
    extra_checks: dict[str, bool] | None = None,
    requested_count: int | None = None,
    insufficiency_reason: str | None = None,
) -> dict[str, Any]:
    """Validate and write one pool without overwriting an existing directory."""

    directory = Path(output_dir)
    if directory.exists():
        raise FileExistsError(f"CANDIDATE_POOL_ALREADY_EXISTS:{directory}")
    rows = [pair.to_dict() for pair in pairs]
    common_checks = {
        "nonempty": bool(rows),
        "canonical_fields_complete": all(_CANONICAL_FIELDS <= row.keys() for row in rows),
        "canonical_text_nonempty": all(
            isinstance(row["canonical_text"], str) and row["canonical_text"].strip()
            for row in rows
        ),
        "gold_lineage_nonempty": all(row["gold_lineage"] for row in rows),
        "task_kind_exact": all(
            row["audit_metadata"].get("task_kind") == task_kind for row in rows
        ),
        "schema_type_exact": all(
            row["audit_metadata"].get("schema_type") == schema_type for row in rows
        ),
        "source_ids_unique": len({row["source_id"] for row in rows}) == len(rows),
        "task_view_ids_unique": len({row["task_view_id"] for row in rows}) == len(rows),
        "provenance_present": all(
            isinstance(row["audit_metadata"].get(provenance_key), dict)
            for row in rows
        ),
    }
    checks = {**common_checks, **(extra_checks or {})}
    validation = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "sample_count": len(rows),
        "checks": checks,
    }
    if validation["status"] != "PASS":
        failed = [name for name, passed in checks.items() if not passed]
        raise ValueError("CANDIDATE_POOL_VALIDATION_FAILED:" + ",".join(failed))

    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )
    payload_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    fingerprints = [
        hashlib.sha256(json.dumps(
            {
                "instruction": row["instruction"],
                "canonical_text": row["canonical_text"],
                "gold_answer": row["gold_answer"],
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")).hexdigest()
        for row in rows
    ]
    upstream_ids = sorted({
        source_id
        for row in rows
        for source_id in row["audit_metadata"][provenance_key].get(
            "original_sample_ids",
            [row["audit_metadata"][provenance_key].get("invoice_source_id")],
        )
        if source_id
    })
    requested = requested_count if requested_count is not None else len(rows)
    if len(rows) < requested and not insufficiency_reason:
        raise ValueError("CANDIDATE_POOL_INSUFFICIENCY_REASON_REQUIRED")
    manifest = {
        "status": "CANDIDATE_POOL" if len(rows) >= requested else "CANDIDATE_POOL_PARTIAL",
        "source": source,
        "schema_type": schema_type,
        "task_kind": task_kind,
        "generator_version": {
            "name": generator_name,
            "version": generator_version,
        },
        "seed": seed,
        "count": len(rows),
        "requested_count": requested,
        "target_met": len(rows) >= requested,
        "shortfall": max(0, requested - len(rows)),
        "insufficiency_reason": insufficiency_reason,
        "provenance": {
            "audit_metadata_key": provenance_key,
            "upstream_source_ids": upstream_ids,
            "upstream_source_count": len(upstream_ids),
            "task_pairs_sha256": payload_hash,
        },
        "statistics": {
            "deduplication": {
                "input_count": len(rows),
                "unique_task_fingerprints": len(set(fingerprints)),
                "duplicate_task_count": len(rows) - len(set(fingerprints)),
                "fingerprint_fields": ["instruction", "canonical_text", "gold_answer"],
            },
            "source_coverage": {
                "upstream_source_count": len(upstream_ids),
                "unique_group_count": len({row["group_id"] for row in rows}),
                "unique_generated_source_count": len({row["source_id"] for row in rows}),
            },
            "task_distribution": dict(sorted(Counter(
                row["audit_metadata"]["task_kind"] for row in rows
            ).items())),
            "schema_distribution": dict(sorted(Counter(
                row["audit_metadata"]["schema_type"] for row in rows
            ).items())),
        },
        "foundation_merged": False,
        "formal_training_data": False,
        "llm_calls": 0,
    }
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "task_pairs.jsonl").write_text(payload, encoding="utf-8")
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (directory / "validation_report.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


__all__ = ["export_candidate_pool", "file_sha256"]
