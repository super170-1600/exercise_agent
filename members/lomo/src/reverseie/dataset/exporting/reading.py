"""Canonical asset decoding, including identity and lossless container types."""
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
import json
from pathlib import Path

from reverseie.core.contracts import GeneratedDataAssetMetadata, NegativeSample, SelectionSpec, TaskPair
from reverseie.core.contracts.negative import CalibratedNegativeSample
from .assets import ASSET_FILENAMES, DataAssetExporter


def payload_types(value, path=()):
    result = []
    if isinstance(value, SelectionSpec):
        return [[list(path), "selection_spec"]]
    if isinstance(value, tuple):
        result.append([list(path), "tuple"])
    if is_dataclass(value):
        children = ((f.name, getattr(value, f.name)) for f in fields(value))
    elif isinstance(value, dict):
        children = value.items()
    elif isinstance(value, (list, tuple)):
        children = enumerate(value)
    else:
        children = ()
    for key, child in children:
        result.extend(payload_types(child, (*path, key)))
    return result


@dataclass(frozen=True)
class LoadedDataAsset:
    asset_metadata: GeneratedDataAssetMetadata
    payload: TaskPair | NegativeSample

    def to_dict(self):
        return {**self.payload.to_dict(), "asset_metadata": self.asset_metadata.to_dict()}


def decode_asset(value) -> LoadedDataAsset:
    """Decode one canonical mapping or JSON string; never discard metadata."""
    if isinstance(value, (str, bytes)):
        try:
            value = json.loads(value)
        except (ValueError, UnicodeError):
            raise ValueError("DATA_ASSET_JSON_INVALID") from None
    if not isinstance(value, dict):
        raise ValueError("DATA_ASSET_PAYLOAD_INVALID")
    if "asset_metadata" not in value:
        raise ValueError("DATA_ASSET_METADATA_MISSING")
    metadata = value["asset_metadata"]
    if not isinstance(metadata, dict):
        raise ValueError("DATA_ASSET_METADATA_INVALID")
    kind = metadata.get("asset_type")
    if not isinstance(kind, str) or kind not in ASSET_FILENAMES:
        raise ValueError("DATA_ASSET_TYPE_UNSUPPORTED")
    try:
        descriptor = GeneratedDataAssetMetadata(**deepcopy(metadata))
        if not isinstance(descriptor.sample_id, str) or not descriptor.sample_id:
            raise ValueError()
        if descriptor.parent_sample_id is not None and not isinstance(descriptor.parent_sample_id, str):
            raise ValueError()
        if not isinstance(descriptor.metadata, dict):
            raise ValueError()
    except (TypeError, ValueError):
        raise ValueError("DATA_ASSET_METADATA_INVALID") from None
    try:
        row = json.loads(json.dumps({k: v for k, v in value.items() if k != "asset_metadata"}))
    except (TypeError, ValueError):
        raise ValueError("DATA_ASSET_PAYLOAD_INVALID") from None
    try:
        fusion = row.get("audit_metadata", {}).get("fusion", {})
        internal = row.get("task_view_id") if kind == "base" else (
            fusion.get("fusion_id") if kind == "competition" else row.get("negative_id"))
        parent = DataAssetExporter._parent_id(row, kind, fusion)
        if (not internal or internal != descriptor.sample_id or parent != descriptor.parent_sample_id
                or (kind != "base" and not parent)
                or (kind == "competition" and parent != row.get("task_view_id"))):
            raise ValueError("DATA_ASSET_ID_CONFLICT")
        if kind == "competition":
            for redundant in (row.get("fusion_id"), descriptor.metadata.get("fusion_id")):
                if redundant is not None and redundant != internal:
                    raise ValueError("DATA_ASSET_ID_CONFLICT")
            if fusion.get("base_task_view_id") != row.get("task_view_id"):
                raise ValueError("DATA_ASSET_ID_CONFLICT")
        # Check all redundant explicit IDs, including every negative change entry.
        for key, expected in (("sample_id", internal), ("parent_sample_id", parent)):
            if key in row and row[key] != expected:
                raise ValueError("DATA_ASSET_ID_CONFLICT")
        if kind in {"negative", "calibrated_negative"}:
            if ("positive_pair_id" in descriptor.metadata
                    and row.get("positive_pair_id") != descriptor.metadata["positive_pair_id"]):
                raise ValueError("DATA_ASSET_ID_CONFLICT")
            for change in row.get("changes", []):
                if change.get("fusion_id") is not None and change["fusion_id"] != parent:
                    raise ValueError("DATA_ASSET_ID_CONFLICT")
        for path, tag in reversed(descriptor.metadata.get("payload_types", [])):
            if not path:
                raise ValueError("DATA_ASSET_PAYLOAD_INVALID")
            target = row
            for key in path[:-1]:
                target = target[key]
            if tag == "tuple":
                if not isinstance(target[path[-1]], (list, tuple)):
                    raise ValueError("DATA_ASSET_PAYLOAD_INVALID")
                target[path[-1]] = tuple(target[path[-1]])
            elif tag == "selection_spec":
                target[path[-1]] = SelectionSpec.from_dict(target[path[-1]])
            else:
                raise ValueError("DATA_ASSET_PAYLOAD_INVALID")
        if kind in {"base", "competition"}:
            selection = row.get("audit_metadata", {}).get("selection_spec")
            if selection is not None and not isinstance(selection, SelectionSpec):
                SelectionSpec.from_dict(selection)
            obj = TaskPair(**row)
            # TaskPair applies defaults; explicit nulls must survive reading.
            for key in ("header_mode", "output_format", "serializer_id"):
                if key in row:
                    setattr(obj, key, row[key])
        else:
            cls = CalibratedNegativeSample if kind == "calibrated_negative" else NegativeSample
            obj = cls(**row)
        return LoadedDataAsset(descriptor, obj)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        if str(exc).startswith("DATA_ASSET_"):
            raise
        raise ValueError("DATA_ASSET_PAYLOAD_INVALID") from None


def iter_assets(path: str | Path):
    """Stream validated canonical envelopes; callers retain metadata when needed."""
    try:
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield decode_asset(line)
    except UnicodeError:
        raise ValueError("DATA_ASSET_JSON_INVALID") from None


def read_assets(path: str | Path) -> list[LoadedDataAsset]:
    return list(iter_assets(path))


def iter_domain_objects(path: str | Path):
    """Business-facing reader: validated formal objects without envelope knowledge."""
    for asset in iter_assets(path):
        yield asset.payload


def encode_asset(obj, asset_type=None, *, source_provenance=None, generation_stage=None):
    """Serialize one formal object through the existing canonical descriptor contract."""
    if isinstance(obj, LoadedDataAsset):
        if asset_type is not None and asset_type != obj.asset_metadata.asset_type:
            raise ValueError("DATA_ASSET_TYPE_CONFLICT")
        record = obj.to_dict()
        decode_asset(record)
        return record
    if asset_type is None:
        if isinstance(obj, CalibratedNegativeSample):
            asset_type = "calibrated_negative"
        elif isinstance(obj, NegativeSample):
            asset_type = "negative"
        elif isinstance(obj, TaskPair):
            asset_type = "competition" if obj.audit_metadata.get("fusion") else "base"
        else:
            raise ValueError("DATA_ASSET_PAYLOAD_INVALID")
    from .assets import GENERATION_STAGES
    if asset_type not in ASSET_FILENAMES:
        raise ValueError("DATA_ASSET_TYPE_UNSUPPORTED")
    if not isinstance(obj, (TaskPair, NegativeSample)):
        raise ValueError("DATA_ASSET_PAYLOAD_INVALID")
    record = DataAssetExporter._with_descriptor(
        obj.to_dict(), asset_type,
        source_provenance or {}, generation_stage or GENERATION_STAGES[asset_type])
    hints = payload_types(obj)
    if hints:
        record["asset_metadata"]["metadata"]["payload_types"] = hints
    decode_asset(record)
    return record


def replace_asset_payload(asset: LoadedDataAsset, payload) -> LoadedDataAsset:
    """Rebuild output identity/type while retaining source provenance and audit metadata."""
    record = encode_asset(payload)
    descriptor = record["asset_metadata"]
    descriptor["source_dataset"] = asset.asset_metadata.source_dataset
    descriptor["source_table"] = asset.asset_metadata.source_table
    inherited = {k: v for k, v in asset.asset_metadata.metadata.items() if k != "payload_types"}
    descriptor["metadata"] = {**inherited, **descriptor["metadata"]}
    return decode_asset(record)


def iter_task_evidence(path: str | Path):
    """Adapt legacy evidence extracts; canonical records undergo full validation."""
    from reverseie.core.contracts.task import TaskEvidence
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except (ValueError, UnicodeError):
                raise ValueError("DATA_ASSET_JSON_INVALID") from None
            if not isinstance(value, dict):
                raise ValueError("DATA_ASSET_PAYLOAD_INVALID")
            if "asset_metadata" in value:
                obj = decode_asset(value).payload
                if not isinstance(obj, TaskPair):
                    raise ValueError("DATA_ASSET_TASK_REQUIRED")
                yield TaskEvidence(obj.canonical_text, obj.gold_lineage)
            else:
                yield TaskEvidence(value.get("canonical_text", ""), value.get("gold_lineage") or [])


def positive_task_pair(value) -> TaskPair:
    """Read-only analysis adapter for current objects and retained bare pair assets.

    Canonical envelopes always pass the existing identity-validating decoder.
    Legacy bare pairs are restored here, never in measurement business code.
    """
    from collections.abc import Mapping
    if isinstance(value, Mapping):
        if "asset_metadata" in value:
            value = decode_asset(dict(value))
        else:
            try:
                value = TaskPair(**deepcopy(dict(value)))
            except (TypeError, ValueError):
                raise ValueError("DATA_ASSET_PAYLOAD_INVALID") from None
    if isinstance(value, LoadedDataAsset):
        value = value.payload
    if not isinstance(value, TaskPair):
        raise ValueError("DATA_ASSET_POSITIVE_PAIR_REQUIRED")
    return deepcopy(value)
