from __future__ import annotations

import json
from typing import Any


SYSTEM_PROMPT = """You are a strict natural-language quality reviewer for information-extraction training data.
Evaluate only natural-language quality, field-value binding clarity, coherence, standalone interpretability, record-dump risk, and IE training suitability. Do not judge factual correctness or plausibility. Do not rewrite the text or infer missing facts. Return only the required JSON object and no markdown."""
SYSTEM_PROMPT += """
Source fields omitted from the passage are allowed and are outside your role. Assess binding clarity only for values actually stated in final_text. Never list an omitted field in unclear_field_bindings and never fail or warn merely because an available source field was omitted."""

SCORES = {
    "naturalness_score", "binding_clarity_score", "coherence_score",
    "standalone_interpretability_score", "ie_training_suitability_score",
}
BOOLS = {
    "record_dump_detected", "schema_order_dependency_detected",
    "unlabeled_value_sequence_detected", "fragmentation_detected",
    "severe_template_artifact_detected",
}
LISTS = {"unclear_field_bindings", "failure_reasons", "warning_reasons", "evidence_spans"}
ALLOWED_KEYS = {"overall_status", *SCORES, *BOOLS, *LISTS, "brief_rationale"}
CONSISTENCY_ERROR = "JUDGE_OUTPUT_INCONSISTENT"
CONSISTENCY_METRICS = (
    "judge_consistency_failures", "judge_consistency_retries",
    "judge_consistency_recovered", "judge_consistency_unresolved",
)


def consistency_errors(value: dict[str, Any]) -> list[str]:
    """Check structured declarations only, before business status normalization."""
    errors = []
    if value["unclear_field_bindings"]:
        if value["binding_clarity_score"] == 5:
            errors.append("UNCLEAR_BINDINGS_WITH_MAX_CLARITY")
        if value["overall_status"] == "PASS":
            errors.append("UNCLEAR_BINDINGS_WITH_PASS")
    return errors


def parse_judgment(raw: str) -> tuple[dict[str, Any] | None, str]:
    try:
        value = json.loads(raw)
    except Exception as exc:
        return None, "PARSE_FAILED:" + type(exc).__name__
    if not isinstance(value, dict) or not ALLOWED_KEYS <= set(value):
        return None, "SCHEMA_KEYS_INVALID"
    value = {key: value[key] for key in ALLOWED_KEYS}
    if not isinstance(value["overall_status"], str) or value["overall_status"] not in {"PASS", "WARNING", "FAIL"}:
        return None, "STATUS_INVALID"
    if any(not isinstance(value[key], int) or isinstance(value[key], bool) or not 1 <= value[key] <= 5 for key in SCORES):
        return None, "SCORE_INVALID"
    if any(not isinstance(value[key], bool) for key in BOOLS):
        return None, "BOOLEAN_INVALID"
    if any(not isinstance(value[key], list) for key in LISTS) or not isinstance(value["brief_rationale"], str):
        return None, "TYPE_INVALID"
    if consistency_errors(value):
        return value, CONSISTENCY_ERROR
    critical = {"naturalness_score", "binding_clarity_score", "standalone_interpretability_score", "ie_training_suitability_score"}
    low_scores = sum(value[key] <= 2 for key in critical)
    objective_fail = (
        value["schema_order_dependency_detected"]
        or value["unlabeled_value_sequence_detected"]
        or (value["severe_template_artifact_detected"] and value["naturalness_score"] <= 2)
        or len(value["unclear_field_bindings"]) > 1
        or low_scores >= 2
    )
    if objective_fail:
        value["overall_status"] = "FAIL"
    elif value["record_dump_detected"] or value["fragmentation_detected"] or value["severe_template_artifact_detected"]:
        value["overall_status"] = "WARNING"
    elif value["overall_status"] == "FAIL":
        value["overall_status"] = "WARNING"
    return value, "PARSED"


class NaturalnessJudge:
    def __init__(self, config: dict[str, Any], llm):
        self.config, self.llm = config or {}, llm
        self.metrics = dict.fromkeys(CONSISTENCY_METRICS, 0)

    def evaluate(self, source, document, deterministic: dict[str, Any], trace_context=None) -> dict[str, Any]:
        enabled = bool(self.config.get("enabled", True))
        if not enabled or self.llm.config.get("mode", "mock") == "mock":
            return {
                "status": "SKIPPED",
                "reason": "DISABLED" if not enabled else "MOCK_MODE",
                "deterministic_warnings": deterministic["warnings"],
                "judgment": None,
            }
        fields = sorted({binding.canonical_field for binding in document.field_bindings})
        payload = {
            "domain": source.domain,
            "expected_language": source.language,
            "final_text": document.canonical_text,
            "available_source_fields_for_context_only": fields,
            "omission_policy": "Omitted fields are allowed and must not affect the judgment.",
            "deterministic_warnings": deterministic["warnings"],
            "required_output_schema": {
                key: ("PASS | WARNING | FAIL" if key == "overall_status" else "integer 1-5" if key in SCORES else "boolean" if key in BOOLS else "array" if key in LISTS else "string")
                for key in sorted(ALLOWED_KEYS)
            },
        }
        if isinstance(trace_context, dict) and trace_context.get("discourse_mode"):
            payload["discourse_quality_requirements"] = {
                "rendering_mode": trace_context["discourse_mode"],
                "record_count": trace_context.get("record_count"),
                "assess_separately_from_factual_correctness": True,
                "check": ["mechanical record-by-record paraphrase",
                          "repeated schema-label phrasing",
                          "unnatural repeated sentence templates",
                          "discourse fragmentation"],
            }
        if hasattr(self.llm,"set_trace_context"):
            self.llm.set_trace_context(getattr(trace_context,"trace_id",document.trace_id),source.source_id,"JUDGE_CALL",["S7_JUDGE"])
        print("NATURALNESS JUDGE LLM DEBUG")
        print({key: self.llm.config.get(key) for key in ("provider", "endpoint", "model", "api_key_env")})
        completion = self.llm.complete(self.config.get("system_prompt", SYSTEM_PROMPT), json.dumps(payload, ensure_ascii=False))
        judgment, parser_status = parse_judgment(completion.content)
        for _ in range(int(self.config.get("parser_retry_count", 0))):
            if judgment is not None:
                break
            repair_payload={"task":"Return a corrected JSON judgment only.","original_input":payload,"invalid_response":completion.content,"parser_error":parser_status}
            completion=self.llm.complete(self.config.get("system_prompt",SYSTEM_PROMPT),json.dumps(repair_payload,ensure_ascii=False))
            judgment,parser_status=parse_judgment(completion.content)
        counts = dict.fromkeys(CONSISTENCY_METRICS, 0)
        attempts = []
        if parser_status == CONSISTENCY_ERROR:
            counts["judge_consistency_failures"] += 1
            counts["judge_consistency_retries"] += 1
            attempts.append({"judgment": judgment, "errors": consistency_errors(judgment)})
            retry_payload = {**payload, "consistency_reminder":
                "Ensure the structured scores, unclear bindings, and overall status are mutually consistent."}
            completion = self.llm.complete(self.config.get("system_prompt", SYSTEM_PROMPT), json.dumps(retry_payload, ensure_ascii=False))
            judgment, parser_status = parse_judgment(completion.content)
            if parser_status == "PARSED":
                counts["judge_consistency_recovered"] += 1
            else:
                counts["judge_consistency_unresolved"] += 1
                counts["judge_consistency_failures"] += int(parser_status == CONSISTENCY_ERROR)
                attempts.append({"judgment": judgment, "parser_status": parser_status})
                for key, count in counts.items():
                    self.metrics[key] += count
                return {"status": "WARNING", "reason": CONSISTENCY_ERROR,
                        "review_required": True, "judgment": None,
                        "deterministic_warnings": deterministic["warnings"],
                        "consistency_attempts": attempts, "consistency_metrics": counts}
        for key, count in counts.items():
            self.metrics[key] += count
        if judgment is None:
            self.llm.record_parser_error("NATURALNESS_JUDGE_" + parser_status)
            return {"status": "FAIL", "reason": parser_status, "deterministic_warnings": deterministic["warnings"], "judgment": None}
        discourse_quality = None
        if isinstance(trace_context, dict) and trace_context.get("discourse_mode"):
            discourse_quality = {
                "status": judgment["overall_status"],
                "coherence_score": judgment["coherence_score"],
                "fragmentation_detected": judgment["fragmentation_detected"],
                "record_dump_detected": judgment["record_dump_detected"],
                "severe_template_artifact_detected": judgment["severe_template_artifact_detected"],
            }
        return {"status": judgment["overall_status"], "reason": parser_status, "deterministic_warnings": deterministic["warnings"], "judgment": judgment,
                "discourse_quality": discourse_quality, "consistency_metrics": counts,
                "consistency_attempts": attempts}
