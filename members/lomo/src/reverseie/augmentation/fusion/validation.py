"""Quality gate for rendered Fusion inputs."""
from copy import deepcopy
import re
from reverseie.core import Fact, GeneratedDocument
from reverseie.core.contracts import (
    GoldLineageView,
    TaskPair,
    ValidationResult,
)
from reverseie.quality import EvidenceChecker, PairValidator, TextValidator
from .discourse_diagnostics import unsupported_relation_markers


_NUMBER = re.compile(r"(?<!\w)-?\d[\d,]*(?:\.\d+)?(?!\w)")


def _target_value_present(value, text: str) -> bool:
    raw = str(value).strip().casefold().replace(",", "")
    folded = text.casefold().replace(",", "")
    if re.fullmatch(r"-?\d+(?:\.\d+)?", raw):
        return any(
            abs(float(raw) - float(token.replace(",", ""))) < 1e-9
            for token in _NUMBER.findall(text)
        )
    return raw in folded


class FusionValidator:
    def __init__(self, quality_config=None):
        self.text_validator = TextValidator(quality_config)
        self.pair_validator = PairValidator()
        self.evidence_checker = EvidenceChecker()

    def validation_result(
        self, pair: TaskPair, text: str
    ) -> ValidationResult:
        facts = [
            Fact(
                f"fusion_{index}",
                fact.record_key,
                fact.canonical_field,
                fact.value,
                fact.evidence,
            )
            for index, fact in enumerate(
                GoldLineageView.from_sequence(pair.gold_lineage)
            )
        ]
        document = GeneratedDocument(pair.source_id, text, facts)
        text_result = self.text_validator.validation_result(
            document, pair.language
        )
        assessment = text_result.metadata["assessment"]
        evidence_result = self.evidence_checker.validation_result(document)
        # JSONL writers sort object keys; restore schema order for the existing
        # order-sensitive validator using the preserved canonical field list.
        # Never reorder the returned pair or infer order from the desired Gold.
        qc_pair = deepcopy(pair)
        qc_pair.canonical_text = text
        order = {field: index for index, field in enumerate(pair.selected_canonical_fields)}
        qc_pair.surface_schema = dict(sorted(qc_pair.surface_schema.items(),
                                             key=lambda item: order.get(item[1], len(order))))
        if qc_pair.serializer == "direct_json_object" and isinstance(qc_pair.gold_answer, dict):
            surface_order = {key: index for index, key in enumerate(qc_pair.surface_schema)}
            qc_pair.gold_answer = dict(sorted(qc_pair.gold_answer.items(),
                key=lambda item: surface_order.get(item[0], len(surface_order))))
        pair_result = self.pair_validator.validation_result(qc_pair)
        errors = [*text_result.error_codes, *pair_result.error_codes]
        if not evidence_result.passed:
            errors.append("FUSION_GOLD_EVIDENCE_MISSING")
        qc = {
            "text": assessment,
            "pair_errors": [],
            "target_evidence_errors": [],
        }
        return ValidationResult.from_codes(
            errors=errors,
            warnings=text_result.warning_codes,
            metadata={"qc": qc},
        )

    def validate(self, pair: TaskPair, text: str) -> dict:
        result = self.validation_result(pair, text)
        if not result.passed:
            raise ValueError(
                "FUSION_QC_FAILED:" + ",".join(result.error_codes)
            )
        return result.metadata["qc"]

    def semantic_validation_result(
        self, pair: TaskPair, text: str, source_records, semantic_judge
    ) -> ValidationResult:
        """Run target-aware hybrid QC without changing legacy ``validate`` behavior."""
        if len({fact["record_key"] for fact in pair.gold_lineage}) > 1:
            from reverseie.task import TaskSpecification
            from reverseie.supervision.target_validation import validate_target_supervision
            spec_value = pair.audit_metadata.get("task_spec")
            if spec_value is None:
                raise ValueError("SEMANTIC_FUSION_TARGET_IDENTITY_REQUIRED")
            task = TaskSpecification(**spec_value)
            targets = task.resolve_target_records(source_records)
            contexts = [row for row in source_records if row not in targets.values()]
            try:
                validate_target_supervision(pair, targets, contexts)
            except ValueError as exc:
                return ValidationResult.from_codes(errors=(str(exc),))
            result = self.validation_result(pair, text)
            errors = list(result.error_codes)
            if unsupported_relation_markers(text, pair.selected_canonical_fields):
                errors.append("FUSION_UNSUPPORTED_RELATION")
            if errors:
                return ValidationResult.from_codes(errors=errors)
            spec = pair.audit_metadata.get("task_spec")
            if spec is None:
                raise ValueError("SEMANTIC_FUSION_TARGET_IDENTITY_REQUIRED")
            return semantic_judge.evaluate(source_records, text, pair.selected_canonical_fields, spec)
        document = GeneratedDocument(pair.source_id, text, [])
        text_result = self.text_validator.validation_result(document, pair.language)
        hard_errors = [*text_result.error_codes]
        if unsupported_relation_markers(text, pair.selected_canonical_fields):
            hard_errors.append("FUSION_UNSUPPORTED_RELATION")
        target_gold = {
            canonical: pair.gold_answer[surface]
            for surface, canonical in pair.surface_schema.items()
            if isinstance(pair.gold_answer, dict) and surface in pair.gold_answer
        }
        missing = [field for field in pair.selected_canonical_fields
                   if field not in target_gold
                   or not _target_value_present(target_gold[field], text)]
        if missing:
            hard_errors.append("FUSION_TARGET_VALUE_MISSING")
        if hard_errors:
            return ValidationResult.from_codes(
                errors=hard_errors, warnings=text_result.warning_codes,
                metadata={"level": "target_preservation_gate",
                          "missing_target_fields": missing,
                          "semantic_judge_result": None})
        task_spec = pair.audit_metadata.get("task_spec", {})
        target_index = next((index for index, record in enumerate(source_records)
                             if all(record.get(field) == value
                                    for field, value in target_gold.items())), None)
        competition_records = [record for index, record in enumerate(source_records)
                               if index != target_index]
        semantic = semantic_judge.evaluate_target(
            target_gold, competition_records, text,
            pair.selected_canonical_fields, task_spec)
        return ValidationResult.from_codes(
            errors=semantic.error_codes,
            warnings=text_result.warning_codes,
            metadata={"level": "target_aware_semantic_fusion_qc",
                      **semantic.metadata})
