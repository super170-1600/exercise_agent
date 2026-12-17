from __future__ import annotations

import hashlib
import json
from typing import Any

from reverseie.core import CanonicalSample
from .base import BaseTaskAdapter


class MappedTaskAdapter(BaseTaskAdapter):
    """Adapter for already-converted instruction/target auxiliary datasets."""

    default_instruction = "Perform the requested information extraction task."

    def _get(self, row: dict[str, Any], logical_name: str, *fallbacks: str, default=None):
        configured = self.config.get("fields", {}).get(logical_name)
        for key in (configured, *fallbacks):
            if key and key in row:
                return row[key]
        return default

    def convert(self, raw_sample: dict[str, Any]) -> CanonicalSample:
        text = self._get(raw_sample, "source_text", "source_text", "text", "canonical_text", "sentence", default="")
        target = self._get(raw_sample, "target", "target", "completion", "label", "labels", "gold_answer")
        instruction = self._get(raw_sample, "instruction", "instruction", "prompt", default=self.default_instruction)
        original_id = self._get(raw_sample, "id", "id", "original_id", "task_view_id")
        if original_id is None:
            digest = hashlib.sha1(json.dumps(raw_sample, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
            original_id = digest
        domain = self._get(raw_sample, "domain", "domain") or self.config.get("domain")
        source = self._get(raw_sample, "source", "source") or self.config.get("source")
        consumed = {x for x in self.config.get("fields", {}).values() if x}
        trace = {key: raw_sample[key] for key in ("original_id", "original_dataset", "source_id", "trace_id") if key in raw_sample}
        trace["original_example_id"] = str(original_id)
        trace["adapter_version"] = "mapped_task_adapter_v1"
        trace["original_record"] = {k: v for k, v in raw_sample.items() if k not in consumed}
        return CanonicalSample(
            id=f"{self.task_name}_{original_id}", task=self.task_name, subtask=None,
            domain=domain, source_text=str(text), instruction=str(instruction), target=target,
            source=source, metadata=trace,
        )
