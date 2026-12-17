"""Serialization and lightweight descriptors for generated data assets."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

from reverseie.core.contracts import GeneratedDataAssetMetadata
from .ownership import OutputOwnership
from .transaction import ExportPlan, commit_export


ASSET_FILENAMES = {
    "base": Path("base/train_pairs.jsonl"),
    "negative": Path("negative/negative_pairs.jsonl"),
    "competition": Path("competition/competition_pairs.jsonl"),
    "calibrated_negative": Path(
        "calibrated_negative/calibrated_negative_pairs.jsonl"
    ),
}

GENERATION_STAGES = {
    "base": "pipeline",
    "negative": "negative_generation",
    "competition": "competition_augmentation",
    "calibrated_negative": "negative_calibration",
}

_SAFE_SUBTYPE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def serialize_jsonl(
    rows: Iterable[Mapping[str, Any]],
    *,
    sort_keys: bool = True,
) -> str:
    """Serialize mappings using the project's stable one-object-per-line format."""
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=sort_keys) + "\n"
        for row in rows
    )


def write_jsonl(
    path: str | Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    sort_keys: bool = True,
    exclusive: bool = False,
) -> None:
    """Create parent directories and write serialized JSONL."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mode = "x" if exclusive else "w"
    with destination.open(mode, encoding="utf-8") as stream:
        stream.write(serialize_jsonl(rows, sort_keys=sort_keys))


class DataAssetExporter:
    """Write canonical generated assets without generating or filtering samples."""

    def __init__(self, root: str | Path, *, overwrite: bool = False):
        self.root = Path(root)
        self.overwrite = overwrite
        self._started = False
        self._pending_contents = {}
        self._manifest = {"total": 0, "assets": {}, "negative_subtypes": {}, "files": []}
        self.ownership = OutputOwnership(root, "manifest.json", ASSET_FILENAMES.values())

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def reset_manifest(self) -> None:
        """Reset in-memory state only; the next export must pass ownership checks."""
        self._started = False
        self._pending_contents = {}
        self._manifest = {"total": 0, "assets": {}, "negative_subtypes": {}, "files": []}

    def manifest(self) -> dict[str, Any]:
        """Return current export statistics without reading or changing disk."""
        from copy import deepcopy
        return deepcopy(self._manifest)

    def preflight(self, planned=()):
        self.preflight_paths()
        return self.ownership.preflight(planned, overwrite=self.overwrite)

    def export(self, asset_type, rows, **kwargs):
        """Commit one canonical asset update as a filesystem transaction."""
        previous = self.manifest()
        pending = dict(self._pending_contents)
        try:
            plan = self.plan(asset_type, rows, **kwargs)
            commit_export([plan])
        except BaseException:
            self._manifest = previous
            self._pending_contents = pending
            raise
        self._pending_contents = {}
        self._started = True
        return self.manifest()

    def plan(
        self,
        asset_type: str,
        rows: Iterable[Any],
        *,
        source_provenance: Mapping[str, Mapping[str, Any]] | None = None,
        classify_by_subtype: bool = False,
        generation_stage: str | None = None,
    ) -> ExportPlan:
        """Build an in-memory canonical update without touching final files."""
        if asset_type not in ASSET_FILENAMES:
            raise ValueError(f"DATA_ASSET_TYPE_UNSUPPORTED:{asset_type}")
        source_provenance = source_provenance or {}
        rows = list(rows)
        from .reading import encode_asset, LoadedDataAsset
        from reverseie.core.contracts import TaskPair, NegativeSample
        exported = [
            encode_asset(row, asset_type, source_provenance=source_provenance,
                         generation_stage=generation_stage)
            if isinstance(row, (TaskPair, NegativeSample, LoadedDataAsset))
            else self._with_descriptor(self._row_dict(row), asset_type, source_provenance,
                                       generation_stage or GENERATION_STAGES[asset_type])
            for row in rows
        ]
        subtype_counts = Counter(
            row["asset_metadata"]["subtype"]
            for row in exported
            if row["asset_metadata"]["subtype"] is not None
        )
        if classify_by_subtype:
            grouped: dict[str, list[dict[str, Any]]] = {}
            for row in exported:
                subtype = row["asset_metadata"]["subtype"]
                if subtype is None:
                    continue
                if not _SAFE_SUBTYPE.fullmatch(subtype) or subtype in {".", ".."}:
                    raise ValueError(f"DATA_ASSET_SUBTYPE_INVALID:{subtype}")
                grouped.setdefault(subtype, []).append(row)
        from .reading import payload_types
        for original, row in zip(rows, exported):
            hints = payload_types(original.payload if isinstance(original, LoadedDataAsset) else original)
            if hints:
                row["asset_metadata"]["metadata"]["payload_types"] = hints
        contents = {ASSET_FILENAMES[asset_type].as_posix(): exported}
        if classify_by_subtype:
            for subtype, subtype_rows in grouped.items():
                contents[f"{asset_type}/by_type/{subtype}.jsonl"] = subtype_rows
        serialized = {name: serialize_jsonl(value) for name, value in contents.items()}
        if asset_type in self._manifest["assets"]:
            raise ValueError("DATA_ASSET_OUTPUT_ALREADY_EXISTS")
        for name in contents:
            self.ownership.path(name)
        self._pending_contents.update(serialized)

        manifest = self.manifest()
        assets = dict(manifest.get("assets") or {})
        assets[asset_type] = len(exported)
        manifest["total"] = sum(assets.values())
        manifest["assets"] = assets
        manifest.setdefault("negative_subtypes", {})
        if asset_type in {"negative", "calibrated_negative"}:
            key = (
                "negative_subtypes"
                if asset_type == "negative"
                else "calibrated_negative_subtypes"
            )
            manifest[key] = dict(subtype_counts)
        manifest["files"] = [*manifest.get("files", []), *contents]
        self._manifest = manifest
        self.preflight_paths()
        return ExportPlan(self.ownership, dict(self._pending_contents), manifest,
                          overwrite=self.overwrite or self._started)

    def preflight_paths(self):
        """Refresh known subtype paths without mutating output state."""
        subtypes = [p.relative_to(self.root).as_posix() for kind in ASSET_FILENAMES
                    for p in (self.root / kind / "by_type").glob("*.jsonl")]
        self.ownership.known_paths = (*[p.as_posix() for p in ASSET_FILENAMES.values()], *subtypes)

    @staticmethod
    def _row_dict(row: Any) -> dict[str, Any]:
        value = row.to_dict() if hasattr(row, "to_dict") else row
        if not isinstance(value, dict):
            raise TypeError("DATA_ASSET_ROW_MAPPING_REQUIRED")
        return dict(value)

    @classmethod
    def _with_descriptor(
        cls,
        row: dict[str, Any],
        asset_type: str,
        source_provenance: Mapping[str, Mapping[str, Any]],
        generation_stage: str,
    ) -> dict[str, Any]:
        if "asset_metadata" in row:
            raise ValueError("DATA_ASSET_METADATA_ALREADY_PRESENT")
        source_id = row.get("source_id")
        provenance = source_provenance.get(str(source_id), {})
        fusion = (row.get("audit_metadata") or {}).get("fusion") or {}
        subtype = cls._subtype(row, asset_type, fusion)
        descriptor = GeneratedDataAssetMetadata(
            sample_id=cls._sample_id(row, asset_type, fusion),
            asset_type=asset_type,
            subtype=subtype,
            source_dataset=cls._optional_string(
                row.get("source_dataset") or provenance.get("source_dataset")
            ),
            source_table=cls._optional_string(
                row.get("source_table")
                or provenance.get("source_table")
                or provenance.get("table")
                or provenance.get("source_path")
            ),
            generation_stage=generation_stage,
            parent_sample_id=cls._parent_id(row, asset_type, fusion),
            metadata=cls._descriptor_details(row, asset_type, fusion),
        )
        result = dict(row)
        result["asset_metadata"] = descriptor.to_dict()
        return result

    @staticmethod
    def _optional_string(value: Any) -> str | None:
        return None if value is None else str(value)

    @staticmethod
    def _sample_id(
        row: Mapping[str, Any], asset_type: str, fusion: Mapping[str, Any]
    ) -> str:
        if asset_type == "competition" and fusion.get("fusion_id") is not None:
            return str(fusion["fusion_id"])
        candidates = {
            "base": ("task_view_id", "sample_id", "id"),
            "negative": ("negative_id", "sample_id", "id"),
            "competition": ("fusion_id", "task_view_id", "sample_id", "id"),
            "calibrated_negative": ("negative_id", "sample_id", "id"),
        }[asset_type]
        for key in candidates:
            if row.get(key) is not None:
                return str(row[key])
        fingerprint = json.dumps(row, ensure_ascii=False, sort_keys=True)
        return "asset_" + sha256(fingerprint.encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def _subtype(
        row: Mapping[str, Any], asset_type: str, fusion: Mapping[str, Any]
    ) -> str | None:
        if asset_type in {"negative", "calibrated_negative"}:
            value = row.get("error_type")
        elif asset_type == "competition":
            value = row.get("fusion_method") or fusion.get("fusion_method")
        else:
            value = row.get("subtype")
        return None if value is None else str(value)

    @staticmethod
    def _parent_id(
        row: Mapping[str, Any], asset_type: str, fusion: Mapping[str, Any]
    ) -> str | None:
        if asset_type in {"negative", "calibrated_negative"}:
            changes = row.get("changes") or ()
            fusion_id = (
                changes[0].get("fusion_id")
                if changes and isinstance(changes[0], dict)
                else None
            )
            value = (
                row.get("parent_sample_id")
                or fusion_id
                or row.get("positive_pair_id")
            )
        elif asset_type == "competition":
            value = (
                row.get("base_task_view_id")
                or fusion.get("base_task_view_id")
                or row.get("parent_sample_id")
            )
        else:
            value = row.get("parent_sample_id")
        return None if value is None else str(value)

    @staticmethod
    def _descriptor_details(
        row: Mapping[str, Any], asset_type: str, fusion: Mapping[str, Any]
    ) -> dict[str, Any]:
        keys = ["trace_id"]
        if asset_type in {"negative", "calibrated_negative"}:
            keys.extend(
                [
                    "positive_pair_id",
                    "strategy",
                    "difficulty",
                    "difficulty_basis",
                    "positive_score",
                    "negative_score",
                    "margin",
                ]
            )
        details = {key: row[key] for key in keys if row.get(key) is not None}
        if asset_type == "competition":
            for key in ("fusion_id", "fusion_method", "fusion_scenario"):
                value = row.get(key) or fusion.get(key)
                if value is not None:
                    details[key] = value
        return details
