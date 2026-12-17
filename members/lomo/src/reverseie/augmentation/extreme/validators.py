from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .metrics import evidence_distances, structural_score, target_dispersion
from .models import ExtremeCandidate, ExtremeDifficultyProfile, ExtremeResult
from .recipes import ExtremeRecipe, RecipeSpec


def normalized_words(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.replace("_", " ").lower()))


def header_leaks(instruction: str, canonical_fields: list[str], aliases: dict[str, list[str]] | None = None) -> list[str]:
    normalized_instruction = f" {normalized_words(instruction)} "
    aliases = aliases or {}
    leaks = []
    for field in canonical_fields:
        terms = [field, *aliases.get(field, [])]
        if any(f" {normalized_words(term)} " in normalized_instruction for term in terms if normalized_words(term)):
            leaks.append(field)
    return sorted(set(leaks))


@dataclass(frozen=True)
class GateResult:
    passed: bool
    reasons: tuple[str, ...] = ()


class ExtremeCapabilityValidator:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.weights = dict(config.get("structural_weights") or {})
        self.aliases = dict(config.get("header_aliases") or {})

    def fact_and_grounding(self, candidate: ExtremeCandidate) -> GateResult:
        reasons: list[str] = []
        records = {str(row.get("_record_key")): row for row in candidate.source_records}
        for value in candidate.gold_values:
            if str(value) not in candidate.extreme_text:
                reasons.append("GOLD_VALUE_MISSING")
        evidence_values = [str(row.value) for row in candidate.evidence if row.evidence and row.evidence in candidate.extreme_text]
        evidence_fields = {row.canonical_field for row in candidate.evidence}
        for field in candidate.canonical_fields:
            if field not in evidence_fields:
                reasons.append("TARGET_FIELD_EVIDENCE_MISSING")
        for value in candidate.gold_values:
            if str(value) not in evidence_values:
                reasons.append("GOLD_EVIDENCE_MISSING")
        for row in candidate.evidence:
            if row.sentence_id < 1:
                reasons.append("EVIDENCE_SENTENCE_NOT_FOUND")
            source_record = records.get(str(row.record_key))
            if source_record is None or row.canonical_field not in source_record:
                reasons.append("SOURCE_FIELD_LINEAGE_MISSING")
            elif str(source_record[row.canonical_field]) != str(row.value):
                reasons.append("SOURCE_VALUE_MISMATCH")
        return GateResult(not reasons, tuple(sorted(set(reasons))))

    def open_schema(self, candidate: ExtremeCandidate, semantic_recoverable: bool | None) -> GateResult:
        leaks = header_leaks(candidate.instruction, candidate.canonical_fields, self.aliases)
        reasons = ["CANONICAL_HEADER_LEAK"] if leaks else []
        if semantic_recoverable is not True:
            reasons.append("OPEN_SCHEMA_NOT_RECOVERABLE")
        if any(str(value).lower() in candidate.instruction.lower() for value in candidate.gold_values):
            reasons.append("ANSWER_VALUE_LEAK")
        return GateResult(not reasons, tuple(reasons))

    @staticmethod
    def long_distance(candidate: ExtremeCandidate, spec: RecipeSpec) -> GateResult:
        sentence_ids = [row.sentence_id for row in candidate.evidence]
        max_distance, _ = evidence_distances(sentence_ids)
        reasons = []
        if len(set(sentence_ids)) < spec.min_evidence_sentences:
            reasons.append("EVIDENCE_SENTENCE_DISPERSION_INSUFFICIENT")
        if max_distance < spec.min_sentence_distance:
            reasons.append("EVIDENCE_DISTANCE_INSUFFICIENT")
        if len(set(sentence_ids)) <= 1:
            reasons.append("ALL_GOLD_VALUES_ONE_SENTENCE")
        return GateResult(not reasons, tuple(reasons))

    @staticmethod
    def multi_record(candidate: ExtremeCandidate, spec: RecipeSpec) -> GateResult:
        reasons = []
        if len(candidate.source_records) < spec.min_records:
            reasons.append("MULTI_RECORD_REQUIRED")
        if any(row.bound_record_key not in {None, row.record_key} for row in candidate.evidence):
            reasons.append("CROSS_RECORD_CONTAMINATION")
        per_field = Counter(row.canonical_field for row in candidate.evidence)
        repeated_fields = {field for field, count in per_field.items() if count > 1}
        if not repeated_fields:
            reasons.append("CROSS_RECORD_CONFUSION_POINT_MISSING")
        return GateResult(not reasons, tuple(reasons))

    @staticmethod
    def distractors(candidate: ExtremeCandidate, minimum: int) -> GateResult:
        reasons = []
        valid = 0
        for row in candidate.distractors:
            value = str(row.get("value", ""))
            if not value or value not in candidate.extreme_text:
                reasons.append("DISTRACTOR_NOT_IN_TEXT")
                continue
            if value in {str(item) for item in candidate.gold_values}:
                reasons.append("DISTRACTOR_EQUALS_GOLD")
                continue
            if not row.get("semantic_related"):
                reasons.append("DISTRACTOR_NOT_TARGET_RELATED")
                continue
            if not row.get("answer_unambiguous"):
                reasons.append("DISTRACTOR_MAKES_GOLD_AMBIGUOUS")
                continue
            valid += 1
        if valid < minimum:
            reasons.append("VALID_DISTRACTOR_SHORTFALL")
        return GateResult(not reasons, tuple(sorted(set(reasons))))

    @staticmethod
    def composite(candidate: ExtremeCandidate, spec: RecipeSpec) -> GateResult:
        reasons = []
        if "open_schema" not in candidate.difficulty_factors:
            reasons.append("COMPOSITE_OPEN_REQUIRED")
        if "retrieve" not in candidate.difficulty_factors:
            reasons.append("COMPOSITE_RETRIEVE_REQUIRED")
        if len(candidate.difficulty_factors) < spec.min_difficulty_factors:
            reasons.append("COMPOSITE_FACTOR_SHORTFALL")
        return GateResult(not reasons, tuple(reasons))

    def validate(self, candidate: ExtremeCandidate, spec: RecipeSpec, *, semantic_recoverable: bool | None = None, naturalness_pass: bool = False) -> ExtremeResult:
        fact = self.fact_and_grounding(candidate)
        reasons = list(fact.reasons)
        capability_results: list[GateResult] = []
        if spec.require_open_schema:
            capability_results.append(self.open_schema(candidate, semantic_recoverable))
        if spec.recipe == ExtremeRecipe.LONG_DISTANCE_BINDING:
            capability_results.append(self.long_distance(candidate, spec))
        if spec.recipe == ExtremeRecipe.MULTI_RECORD_BINDING:
            capability_results.append(self.multi_record(candidate, spec))
        if spec.min_distractors:
            capability_results.append(self.distractors(candidate, spec.min_distractors))
        if spec.recipe == ExtremeRecipe.COMPOSITE_HARD:
            capability_results.append(self.composite(candidate, spec))
        for result in capability_results:
            reasons.extend(result.reasons)
        leaks = header_leaks(candidate.instruction, candidate.canonical_fields, self.aliases)
        sentence_ids = [row.sentence_id for row in candidate.evidence]
        max_distance, mean_distance = evidence_distances(sentence_ids)
        structural = structural_score(candidate, self.weights)
        schema = float("open_schema" in candidate.difficulty_factors) + float(candidate.valid_competitor_count > 0)
        content = target_dispersion(candidate) + float(len(candidate.source_records) > 1) + len(candidate.distractors)
        m0 = candidate.m0_result or {}
        capability_pass = all(result.passed for result in capability_results)
        if not naturalness_pass:
            reasons.append("NATURALNESS_NOT_PASS")
        accepted = fact.passed and capability_pass and naturalness_pass
        profile = ExtremeDifficultyProfile(
            sample_id=candidate.sample_id, recipe=candidate.recipe,
            open_schema="open_schema" in candidate.difficulty_factors,
            retrieve_oriented="retrieve" in candidate.difficulty_factors,
            target_field_count=len(candidate.canonical_fields), record_count=len(candidate.source_records),
            evidence_sentence_count=len(set(sentence_ids)), evidence_paragraph_count=len({row.paragraph_id for row in candidate.evidence}),
            cross_sentence_binding_count=max(0, len(set(sentence_ids))-1), max_evidence_sentence_distance=max_distance,
            mean_evidence_sentence_distance=mean_distance, distractor_count=len(candidate.distractors),
            valid_competitor_count=candidate.valid_competitor_count,
            has_temporal_revision="temporal_revision" in candidate.difficulty_factors,
            has_state_revision="state_revision" in candidate.difficulty_factors,
            has_measurement_revision="measurement_revision" in candidate.difficulty_factors,
            canonical_header_leak_count=len(leaks), target_dispersion_score=target_dispersion(candidate),
            structural_difficulty=structural, schema_difficulty=schema, content_binding_difficulty=content,
            fact_gate_pass=fact.passed, gold_grounding_pass=fact.passed,
            capability_gate_pass=capability_pass, naturalness_pass=naturalness_pass,
            m0_gold_rank=m0.get("gold_rank"), m0_entropy=m0.get("H_cand"), m0_margin=m0.get("margin"),
            delta_entropy=m0.get("delta_H"), delta_margin=m0.get("delta_margin"),
            final_status="ACCEPTED" if accepted else "REJECTED", rejection_reasons=sorted(set(reasons)),
        )
        return ExtremeResult(candidate, profile, accepted, profile.rejection_reasons)
