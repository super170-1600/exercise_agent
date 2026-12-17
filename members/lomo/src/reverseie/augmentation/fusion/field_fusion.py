"""Legacy Field Fusion, retained only to reproduce historical experiments.

Not included in the active experiment runner.
"""
from .base import FusionStrategy


class FieldFusion(FusionStrategy):
    fusion_method = "field"

    def render(self, pair, context, record_order):
        passages = []
        for cells in context.cells(pair, record_order if len(context.target_records) > 1 else None):
            if pair.language == "zh":
                passages.append("该记录中，" + "，".join(f"{label}为{value}" for _, label, value in cells) + "。")
            else:
                passages.append("In this record, " + ", and ".join(f"{label} is {value}" for _, label, value in cells) + ".")
        return " ".join(passages), {"rendering": "deterministic_field_clauses",
                                    "record_evidence": [[p] for p in passages],
                                    "record_evidence_order": list(record_order) if len(context.target_records) > 1 else list(range(len(context.records)))}
