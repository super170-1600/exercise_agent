from __future__ import annotations

from collections import defaultdict
from typing import Any

from reverseie.core import Fact, FieldBinding, SourceItem

from .evidence_checker import EvidenceChecker


class SourceFieldBinder:
    """Audit every source field; model facts are claims, never truth."""

    def __init__(self, evidence: EvidenceChecker | None = None):
        self.evidence = evidence or EvidenceChecker()

    def bind(self, source: SourceItem, canonical_text: str,
             reported: list[dict[str, Any]]) -> tuple[list[Fact], list[FieldBinding]]:
        by_key = defaultdict(list)
        for row in reported:
            by_key[(row["record_key"], row["canonical_field"])].append(row)
        facts, bindings = [], []
        valid_keys = set()
        for index, record in enumerate(source.records, 1):
            prompt_key = f"record_{index}"
            actual_key = str(record["_record_key"])
            for field, source_value in record.items():
                if field.startswith("_"):
                    continue
                valid_keys.add((prompt_key, field))
                candidates = by_key.get((prompt_key, field), [])
                if not candidates:
                    bindings.append(FieldBinding(actual_key, field, source_value, "OMITTED", reason="MODEL_DID_NOT_REPORT_FIELD"))
                    continue
                if len(candidates) != 1:
                    bindings.append(FieldBinding(actual_key, field, source_value, "CONFLICTED", reason="DUPLICATE_FIELD_REPORT"))
                    continue
                row = candidates[0]
                evidence = row["evidence"]
                if row["value"] != source_value:
                    bindings.append(FieldBinding(actual_key, field, source_value, "CONFLICTED", evidence, "SOURCE_VALUE_MISMATCH", row["fact_id"]))
                    continue
                fact = Fact(row["fact_id"], actual_key, field, source_value, evidence, row.get("semantic_type", "string"))
                if not self.evidence.is_supported(canonical_text, fact):
                    bindings.append(FieldBinding(actual_key, field, source_value, "CONFLICTED", evidence, "EVIDENCE_NOT_SUPPORTED", row["fact_id"]))
                    continue
                facts.append(fact)
                bindings.append(FieldBinding(actual_key, field, source_value, "SUPPORTED", evidence, fact_id=row["fact_id"]))
        if any(key not in valid_keys for key in by_key):
            raise RuntimeError("GENERATION_SCHEMA_MISMATCH")
        return facts, bindings
