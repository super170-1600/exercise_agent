from __future__ import annotations

from typing import Any

from reverseie.core import CanonicalSample
from .common import MappedTaskAdapter

ONDEMAND_SUBTASKS = {
    "fixed_schema", "semantic_schema", "partial_schema", "open_schema",
    "negative_schema", "conditional_schema", "unknown",
}


class OnDemandTaskAdapter(MappedTaskAdapter):
    task_name = "ondemand"

    def convert(self, raw_sample: dict[str, Any]) -> CanonicalSample:
        sample = super().convert(raw_sample)
        explicit = raw_sample.get("subtask")
        if explicit is None:
            header = raw_sample.get("header_type") or raw_sample.get("header_mode")
            explicit = {"fixed_header": "fixed_schema", "fixed": "fixed_schema", "open_header": "open_schema", "open": "open_schema"}.get(header, "unknown")
        if explicit not in ONDEMAND_SUBTASKS:
            explicit = "unknown"
        metadata = dict(sample.metadata)
        for key in ("source_id", "group_id", "trace_id", "gold_lineage", "serializer", "header_type", "language"):
            if key in raw_sample:
                metadata[key] = raw_sample[key]
        return CanonicalSample(**{**sample.to_dict(), "subtask": explicit, "source": sample.source or "stage2", "metadata": metadata})
