"""Structured semantic review for fused multi-record text."""
from __future__ import annotations

import json
from typing import Any

from reverseie.core.contracts import ValidationResult


SEMANTIC_KEYS = {
    "target_preservation", "target_binding", "competition_interference",
    "unsupported_fact", "missing_target_information", "overall",
}
SYSTEM_PROMPT = """Review a competition-fused information-extraction passage. The target record is the only extraction objective. Require every target value and its entity-field binding to remain recoverable. Competition records are distractors: they may be incomplete and need not be reconstructed. Reject only when competition content replaces a target value, swaps an attribute into the target, makes the target binding ambiguous, or when the passage invents unsupported time, causal, transport, source, ownership, destination, delivery, or transaction-purpose relations. Return only the required JSON object; do not rewrite the passage."""


def parse_semantic_judgment(raw: str) -> dict[str, Any]:
    if isinstance(raw, str) and raw.strip().startswith("```"):
        lines = raw.strip().splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            raw = "\n".join(lines[1:-1])
    value = json.loads(raw)
    if not isinstance(value, dict) or not SEMANTIC_KEYS <= set(value):
        raise ValueError("SEMANTIC_FUSION_JUDGE_SCHEMA_INVALID")
    value = {key: value[key] for key in SEMANTIC_KEYS}
    for key in ("target_preservation", "target_binding", "competition_interference"):
        if not isinstance(value[key], str) or value[key] not in {"PASS", "FAIL"}:
            raise ValueError("SEMANTIC_FUSION_JUDGE_STATUS_INVALID")
    for key in ("unsupported_fact", "missing_target_information"):
        if not isinstance(value[key], bool):
            raise ValueError("SEMANTIC_FUSION_JUDGE_TYPE_INVALID")
    if not isinstance(value["overall"], str) or value["overall"] not in {"PASS", "FAIL"}:
        raise ValueError("SEMANTIC_FUSION_JUDGE_STATUS_INVALID")
    objective_pass = (
        value["target_preservation"] == "PASS"
        and value["target_binding"] == "PASS"
        and value["competition_interference"] == "PASS"
        and not value["unsupported_fact"]
        and not value["missing_target_information"])
    if (value["overall"] == "PASS") != objective_pass:
        raise ValueError("SEMANTIC_FUSION_JUDGE_INCONSISTENT")
    return value


class SemanticFusionJudge:
    def __init__(self, llm):
        self.llm = llm

    def evaluate_target(self, target_gold, competition_records, generated_text,
                        selected_fields, task_spec):
        payload = {
            "target_gold": {
                field: target_gold[field] for field in selected_fields if field in target_gold
            },
            "competition_records": [
                {field: row[field] for field in selected_fields if field in row}
                for row in competition_records],
            "generated_text": generated_text,
            "selected_fields": list(selected_fields),
            "task_spec": task_spec,
            "required_output_schema": {
                "target_preservation": "PASS | FAIL",
                "target_binding": "PASS | FAIL",
                "competition_interference": "PASS | FAIL",
                "unsupported_fact": "boolean",
                "missing_target_information": "boolean",
                "overall": "PASS | FAIL",
            },
        }
        completion = self.llm.complete(SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False))
        judgment = parse_semantic_judgment(completion.content)
        return ValidationResult.from_codes(
            errors=() if judgment["overall"] == "PASS" else ("SEMANTIC_FUSION_FAILED",),
            metadata={"semantic_judge_result": judgment})

    def evaluate(self, source_records, generated_text, selected_fields, task_spec):
        """Compatibility adapter treating the first record as the target."""
        if not source_records:
            raise ValueError("SEMANTIC_FUSION_TARGET_REQUIRED")
        if task_spec.get("task_type") == "multi_target":
            from reverseie.task import TaskSpecification
            spec = TaskSpecification(**task_spec)
            targets = spec.resolve_target_records(source_records)
            contexts = [row for row in source_records if row not in targets.values()]
            if spec.extraction_scope == "all_records" and contexts:
                raise ValueError("SELECTION_ALL_RECORDS_WITH_DISTRACTORS")
            return self.evaluate_targets(targets, contexts, generated_text, selected_fields, task_spec)
        return self.evaluate_target(source_records[0], source_records[1:], generated_text,
                                    selected_fields, task_spec)

    def evaluate_targets(self, targets, competition_records, generated_text, selected_fields, task_spec):
        if not targets:
            raise ValueError("SEMANTIC_FUSION_TARGET_REQUIRED")
        results = {key: self.evaluate_target(row, [*competition_records, *(other for k, other in targets.items() if k != key)], generated_text, selected_fields, task_spec)
                   for key, row in targets.items()}
        return ValidationResult.from_codes(
            errors=tuple(code for result in results.values() for code in result.error_codes),
            metadata={"target_judgments": {key: result.metadata for key, result in results.items()}})
