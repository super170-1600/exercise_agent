"""Output-only mutations on the exact shared Fusion text.

Candidate roles and schema substitutions are explicit task configuration, never
inferred from competition patterns or treated as observed model diagnoses.
"""
from copy import deepcopy
from hashlib import sha256
import json

from reverseie.core import Fact
from reverseie.core.contracts import (
    FusionAuditView,
    FusionSample,
    NegativeChangeView,
    NegativeSample,
    TaskPair,
)
from reverseie.quality import EvidenceChecker
from reverseie.pairing.serializers import default_registry
from .validation import validate_supervision


class NegativeBuilder:
    def __init__(self, *, value_fields=(), entity_fields=(), binding_fields=(), schema_confusions=None):
        self.roles = {"value_swap": tuple(value_fields), "entity_swap": tuple(entity_fields),
                      "attribute_binding_swap": tuple(binding_fields)}
        self.schema_confusions = dict(schema_confusions or {})

    def build(self, sample: FusionSample, positive: TaskPair) -> list[NegativeSample]:
        if len(sample.lineage.target_records) != 1:
            raise ValueError("NEGATIVE_MULTI_TARGET_UNSUPPORTED")
        # Validate caller-supplied Gold against target records, and its link to x.
        fusion_audit = FusionAuditView.from_mapping(
            positive.audit_metadata.get("fusion", {})
        )
        if (
            positive.canonical_text != sample.input_text
            or fusion_audit.fusion_id != sample.fusion_id
        ):
            raise ValueError("NEGATIVE_POSITIVE_INPUT_MISMATCH")
        _, schema, rows = validate_supervision(sample, positive)
        lineage = sample.lineage
        results, seen = [], set()
        checker = EvidenceChecker()

        def emit(strategy, changed_rows, changed_schema, change):
            change_view = NegativeChangeView.from_mapping(change)
            output = default_registry.serialize(positive.serializer, changed_schema, changed_rows)
            fingerprint = json.dumps(output, ensure_ascii=False, sort_keys=True)
            if output == positive.gold_answer or fingerprint in seen:
                return
            seen.add(fingerprint)
            identity = json.dumps([sample.fusion_id, strategy, output], ensure_ascii=False, sort_keys=True)
            results.append(NegativeSample(
                instruction=positive.instruction, input=sample.input_text, output=deepcopy(output),
                gold_output=deepcopy(positive.gold_answer), error_type=strategy,
                strategy=strategy, difficulty="uncalibrated",
                generation_reason="Controlled output mutation; not an observed model error. " + change_view.reason,
                changes=[dict(change, fusion_id=sample.fusion_id)], source_id=positive.source_id,
                positive_pair_id=positive.task_view_id,
                negative_id="neg_" + sha256(identity.encode()).hexdigest()[:24],
                serializer=positive.serializer, difficulty_basis="not_measured"))

        for strategy, fields in self.roles.items():
            for surface, field in schema.items():
                if field not in fields or field not in sample.selected_fields:
                    continue
                for row_index, row in enumerate(rows):
                    for context_index, candidate in enumerate(
                        lineage.context_records
                    ):
                        value = candidate.get(field)
                        if field not in candidate or value is None or value == row.get(surface):
                            continue
                        if type(value) is not type(row.get(surface)):
                            continue
                        if not checker.is_supported(sample.input_text, Fact("candidate", "context", field, value, str(value))):
                            continue
                        changed = deepcopy(rows)
                        changed[row_index][surface] = deepcopy(value)
                        emit(strategy, changed, schema, {
                            "field": field, "row_index": row_index, "context_row_index": context_index,
                            "before": deepcopy(row[surface]), "after": deepcopy(value),
                            "reason": "Use a different value from a rendered real context row."})
                        break
        # Renaming a required output key is wrong only for a fixed output schema.
        if positive.header_type == "fixed_header":
            for old, new in self.schema_confusions.items():
                if old not in schema or not isinstance(new, str) or not new or new in schema:
                    continue
                renamed = {new if k == old else k: v for k, v in schema.items()}
                changed = [{new if k == old else k: deepcopy(v) for k, v in row.items()} for row in rows]
                emit("schema_confusion", changed, renamed, {
                    "before": old, "after": new,
                    "reason": "Replace a required fixed-schema output header with an explicitly configured alternative."})
        return results
