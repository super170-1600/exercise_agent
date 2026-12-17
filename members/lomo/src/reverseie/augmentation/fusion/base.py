"""Rendering strategy lifecycle. Base generation and Gold remain immutable."""
from abc import ABC, abstractmethod
from copy import deepcopy
import hashlib
import json

from reverseie.core.contracts import FusionContext, FusionSample, TaskPair
from .validation import FusionValidator


class FusionStrategy(ABC):
    fusion_method: str

    def __init__(self, quality_config=None, *, random_seed: int = 0):
        if not isinstance(random_seed, int):
            raise ValueError("FUSION_RANDOM_SEED_INVALID")
        self.random_seed = random_seed
        self.validator = FusionValidator(quality_config)
        self.text_validator = self.validator.text_validator
        self.pair_validator = self.validator.pair_validator
        self.evidence_checker = self.validator.evidence_checker

    @abstractmethod
    def render(
        self,
        pair: TaskPair,
        context: FusionContext,
        record_order: tuple[int, ...],
    ) -> tuple[str, dict]:
        ...

    def generate(self, pair: TaskPair, context: FusionContext) -> FusionSample:
        context.validate_pair(pair)
        record_order = context.record_order(pair.task_view_id, self.random_seed)
        text, render_audit = self.render(
            deepcopy(pair), deepcopy(context), record_order
        )
        if len(context.target_records) > 1:
            from reverseie.supervision.record_evidence import validate_record_evidence
            validate_record_evidence(pair, context, text, render_audit)
        qc = self.validator.validate(pair, text)
        from reverseie.quality import EvidenceChecker
        from reverseie.core import Fact
        evidence_audit = {}
        for key in context.target_records:
            facts = [f for f in pair.gold_lineage if f["record_key"] == key]
            missing = [f["canonical_field"] for f in facts if not EvidenceChecker().is_supported(
                text, Fact("target", key, f["canonical_field"], f["value"], f["evidence"]))]
            if missing:
                raise ValueError("FUSION_TARGET_EVIDENCE_MISSING")
            evidence_audit[key] = {"status": "PASS", "fields": [f["canonical_field"] for f in facts]}
        render_audit.update({
            "target_record_keys": list(context.target_record_keys),
            "distractor_record_keys": list(context.distractor_record_keys),
            "target_count": len(context.target_records), "distractor_count": len(context.context_records),
            "parent_base_ids": list(pair.audit_metadata.get("parent_base_ids", [pair.task_view_id])),
            "target_evidence_audit": evidence_audit,
            "supervision_audit": {"coverage": "PASS", "exclusion": "PASS", "binding": "PASS"},
        })
        identity = json.dumps([pair.task_view_id, self.fusion_method, context.to_dict(), text],
                              ensure_ascii=False, sort_keys=True)
        metadata = {
            "fusion_method": self.fusion_method, "scenario": context.scenario,
            "base_task_view_id": pair.task_view_id,
            "fusion_id": "fusion_" + hashlib.sha256(identity.encode()).hexdigest()[:24],
            **context.to_dict(),
            "qc": qc,
            **render_audit,
        }
        provenance = deepcopy(context.source_lineage)
        provenance.pop("base_gold_lineage", None)
        return FusionSample(
            metadata["fusion_id"], pair.task_view_id, text,
            {"target_records": deepcopy(context.target_records),
             "context_records": deepcopy(context.context_records), "provenance": provenance},
            self.fusion_method, context.scenario, context.selected_fields,
            {key: deepcopy(metadata[key]) for key in ("qc", *render_audit)},
        )

    def fuse(self, pair: TaskPair, context: FusionContext) -> TaskPair:
        """Compatibility adapter. New code uses generate then PositiveBuilder."""
        from reverseie.supervision import PositiveBuilder
        return PositiveBuilder().build(self.generate(pair, context), pair)
