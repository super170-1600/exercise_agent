"""Experimental registry smoke envelope, separate from canonical training assets."""
from copy import deepcopy


def encode_schema_registry_sample(result: dict) -> dict:
    if not result.get("parent_id") or result.get("cs_level") not in {"low", "mid", "high"}:
        raise ValueError("INVALID_SCHEMA_REGISTRY_SAMPLE")
    if "asset_type" in result:
        raise ValueError("SCHEMA_REGISTRY_ALREADY_ENCODED")
    return {"asset_type": "schema_registry_augmented", **deepcopy(result)}


def decode_schema_registry_sample(row: dict) -> dict:
    result = deepcopy(row)
    if result.pop("asset_type", None) != "schema_registry_augmented":
        raise ValueError("INVALID_SCHEMA_REGISTRY_ASSET_TYPE")
    encode_schema_registry_sample(result)
    return result
