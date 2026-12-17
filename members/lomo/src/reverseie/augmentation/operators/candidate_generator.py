from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace

from reverseie.core import CanonicalSample
from reverseie.complexity.target_matcher import extract_target_values, match_target
from .models import GeneratedCandidate
from .operators import ComplexityOperator
from .prompts import DIFFICULTY_STRATEGIES, build_extraction_aware_prompt, build_prompt, build_schema_retry_prompt
from .placeholders import restore_placeholders, validate_placeholders

LITERAL_PATTERN = re.compile(r"(?<!\w)(?:[$¥€£]\s*)?\d[\d,]*(?:\.\d+)?(?:%|\b)|\b\d{4}-\d{1,2}-\d{1,2}\b")


NUMERIC_LITERAL_PATTERN = re.compile(
    r"(?<![0-9])(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?![0-9])"
)


def extract_numeric_literals(text: str) -> set[str]:
    """Extract numeric atoms next to CJK text and unit symbols safely."""
    return {match.group(0).replace(",", "").casefold() for match in NUMERIC_LITERAL_PATTERN.finditer(text)}


def validate_facts(original_text: str, candidate_text: str, gold_values: list[str]) -> dict:
    missing = [value for value in gold_values if not match_target(candidate_text, value).matched]
    original_literals = extract_numeric_literals(original_text)
    candidate_literals = extract_numeric_literals(candidate_text)
    introduced = sorted(candidate_literals - original_literals)
    reasons = (["MISSING_GOLD_VALUE"] if missing else []) + (["INTRODUCED_NUMERIC_LITERAL"] if introduced else [])
    return {"passed": not reasons, "missing_values": missing, "introduced_numeric_literals": introduced, "reject_reasons": reasons}


class CandidateGenerator:
    def __init__(self, llm, num_candidates: int = 3):
        self.llm, self.num_candidates = llm, num_candidates

    def generate(self, sample: CanonicalSample, operator: ComplexityOperator) -> list[GeneratedCandidate]:
        values = extract_target_values(sample.target)
        system, user = build_prompt(sample, operator, values, self.num_candidates)
        return self._complete(sample, operator, system, user)

    def generate_with_placeholders(self, sample: CanonicalSample, placeholder_text: str, placeholder_map: dict, operator: ComplexityOperator) -> list[GeneratedCandidate]:
        protected = replace(sample, source_text=placeholder_text, target={"placeholders": list(placeholder_map)})
        system, user = build_prompt(protected, operator, list(placeholder_map), self.num_candidates)
        candidates = self._complete(sample, operator, system, user)
        for candidate in candidates:
            validation = validate_placeholders(candidate.text, placeholder_map)
            candidate.generation_metadata["placeholder_validation"] = validation
            if validation["passed"]:
                candidate.text, spans = restore_placeholders(candidate.text, placeholder_map)
                candidate.generation_metadata["gold_spans"] = spans
                candidate.generation_metadata["span_source"] = "native_placeholder"
            else:
                candidate.reject_reasons.extend(validation["reject_reasons"])
        return candidates

    def generate_extraction_aware(self, sample: CanonicalSample, operator: ComplexityOperator, max_schema_retries: int = 0) -> list[GeneratedCandidate]:
        values = extract_target_values(sample.target)
        system, user = build_extraction_aware_prompt(sample, operator, values, self.num_candidates)
        return self._complete_extraction_aware(sample, operator, system, user, max_schema_retries)

    def generate_extraction_aware_with_placeholders(self, sample: CanonicalSample, placeholder_text: str, placeholder_map: dict, operator: ComplexityOperator, max_schema_retries: int = 1) -> list[GeneratedCandidate]:
        protected = replace(sample, source_text=placeholder_text, target={"placeholders": list(placeholder_map)})
        system, user = build_extraction_aware_prompt(protected, operator, list(placeholder_map), self.num_candidates)
        candidates = self._complete_extraction_aware(sample, operator, system, user, max_schema_retries)
        for candidate in candidates:
            validation = validate_placeholders(candidate.text, placeholder_map)
            metadata = candidate.generation_metadata
            metadata.update({"placeholder_mode": "native_gold_placeholder", "placeholder_valid": validation["passed"], "placeholder_validation": validation, "gold_span_available": False, "gold_span_count": 0, "restore_valid": False})
            if not validation["passed"]:
                candidate.reject_reasons.extend(validation["reject_reasons"])
                continue
            candidate.text, spans = restore_placeholders(candidate.text, placeholder_map)
            restore_valid = all(candidate.text[s["span_start"]:s["span_end"]] == s["value"] for s in spans)
            metadata.update({"gold_spans": spans, "gold_span_available": bool(spans), "gold_span_count": len(spans), "restore_valid": restore_valid})
            if not restore_valid:
                candidate.reject_reasons.append("GOLD_RESTORE_MISMATCH")
        return candidates

    def _complete_extraction_aware(self, sample, operator, system, user, max_schema_retries):
        previous = ""
        for attempt in range(max_schema_retries + 1):
            call_system, call_user = (system, user) if attempt == 0 else build_schema_retry_prompt(user, previous, self.num_candidates)
            completion = self.llm.complete(call_system, call_user)
            previous = completion.content
            metadata = {"request_id": getattr(completion,"request_id",None), "model": getattr(completion,"model",None), "response_source": getattr(completion,"response_source", "provider" if attempt == 0 else "provider_schema_retry"), "schema_attempt": getattr(completion,"schema_attempt",attempt + 1), "schema_retry_used": getattr(completion,"schema_retry_used",attempt > 0)}
            try:
                return self.parse_extraction_aware(sample, operator, completion.content, metadata)
            except RuntimeError:
                if attempt == max_schema_retries:
                    if max_schema_retries == 0:
                        raise RuntimeError("EXTRACTION_AWARE_INVALID_RESPONSE")
                    raise RuntimeError("generation_schema_rejected")
        raise RuntimeError("generation_schema_rejected")

    def parse_extraction_aware(self, sample: CanonicalSample, operator: ComplexityOperator, content: str, completion_metadata: dict | None = None) -> list[GeneratedCandidate]:
        completion_metadata = completion_metadata or {}
        try:
            rows = json.loads(content)["candidates"]
            if not isinstance(rows, list) or len(rows) != self.num_candidates:
                raise ValueError
            result = []
            for index, row in enumerate(rows, 1):
                text, applied = row["text"].strip(), row["applied_structural_operator"]
                strategies = row["selected_difficulty_strategies"]
                if not text or applied != operator.value or not isinstance(strategies, list) or not 1 <= len(strategies) <= 2 or any(strategy not in DIFFICULTY_STRATEGIES for strategy in strategies) or not isinstance(row["gold_uniquely_recoverable"], bool):
                    raise ValueError
                digest = hashlib.sha1(f"{sample.id}:eag:{operator.value}:{index}:{text}".encode("utf-8")).hexdigest()[:20]
                metadata = {**completion_metadata, "candidate_index":index, "applied_structural_operator":applied, "selected_difficulty_strategies":strategies, "difficulty_rationale":str(row.get("difficulty_rationale","")), "gold_uniquely_recoverable":row["gold_uniquely_recoverable"], "audit_is_self_reported":True, "placeholder_mode":"legacy_source_no_native_spans"}
                result.append(GeneratedCandidate(f"eag_{digest}",operator.value,text,metadata))
            return result
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError) as exc:
            if hasattr(self.llm,"record_parser_error"): self.llm.record_parser_error("EXTRACTION_AWARE_INVALID_RESPONSE")
            raise RuntimeError("EXTRACTION_AWARE_INVALID_RESPONSE") from exc

    def _complete(self, sample: CanonicalSample, operator: ComplexityOperator, system: str, user: str) -> list[GeneratedCandidate]:
        completion = self.llm.complete(system, user)
        try:
            data = json.loads(completion.content)
            texts = data["candidates"]
            if not isinstance(texts, list) or len(texts) != self.num_candidates or not all(isinstance(text, str) and text.strip() for text in texts):
                raise ValueError
        except (json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
            if hasattr(self.llm, "record_parser_error"):
                self.llm.record_parser_error("TSC_GEN_INVALID_RESPONSE")
            raise RuntimeError("TSC_GEN_INVALID_RESPONSE") from exc
        result = []
        for index, text in enumerate(texts, 1):
            digest = hashlib.sha1(f"{sample.id}:{operator.value}:{index}:{text}".encode("utf-8")).hexdigest()[:20]
            result.append(GeneratedCandidate(f"tscg_{digest}", operator.value, text.strip(), {"request_id": getattr(completion, "request_id", None), "model": getattr(completion, "model", None), "candidate_index": index}))
        return result
