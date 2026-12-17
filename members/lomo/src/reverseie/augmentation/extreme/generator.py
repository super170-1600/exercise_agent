from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .models import ExtremeCandidate, ExtremeResult
from .recipes import ExtremeRecipe, RecipeSpec
from .trace import ExtremeCostFunnel, ExtremeTrace
from .validators import ExtremeCapabilityValidator, GateResult, header_leaks


SemanticJudge = Callable[[ExtremeCandidate], bool]
NaturalnessJudge = Callable[[ExtremeCandidate], dict[str, Any]]


@dataclass
class ExtremeBranch:
    config: dict[str, Any]
    validator: ExtremeCapabilityValidator
    funnel: ExtremeCostFunnel

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "ExtremeBranch":
        return cls(config, ExtremeCapabilityValidator(config), ExtremeCostFunnel())

    def _capability_gates(self, candidate: ExtremeCandidate, spec: RecipeSpec) -> list[GateResult]:
        results: list[GateResult] = []
        if spec.recipe == ExtremeRecipe.LONG_DISTANCE_BINDING:
            results.append(self.validator.long_distance(candidate, spec))
        if spec.recipe == ExtremeRecipe.MULTI_RECORD_BINDING:
            results.append(self.validator.multi_record(candidate, spec))
        if spec.min_distractors:
            results.append(self.validator.distractors(candidate, spec.min_distractors))
        if spec.recipe == ExtremeRecipe.COMPOSITE_HARD:
            results.append(self.validator.composite(candidate, spec))
        return results

    def process(
        self,
        candidate: ExtremeCandidate,
        spec: RecipeSpec,
        *,
        semantic_judge: SemanticJudge | None,
        naturalness_judge: NaturalnessJudge,
    ) -> tuple[ExtremeResult, ExtremeTrace]:
        trace = ExtremeTrace(candidate.source_id, candidate.recipe)
        self.funnel.mark("generated")
        fact = self.validator.fact_and_grounding(candidate)
        trace.add("fact_grounding", "PASS" if fact.passed else "FAIL", reasons=list(fact.reasons))
        if not fact.passed:
            self.funnel.mark("fact_or_grounding_rejected")
            return self.validator.validate(candidate, spec, semantic_recoverable=False, naturalness_pass=False), trace

        cheap = self._capability_gates(candidate, spec)
        lexical_leaks = header_leaks(candidate.instruction, candidate.canonical_fields, self.validator.aliases) if spec.require_open_schema else []
        cheap_pass = all(row.passed for row in cheap) and not lexical_leaks
        trace.add("capability_cheap", "PASS" if cheap_pass else "FAIL", reasons=[reason for row in cheap for reason in row.reasons], header_leaks=lexical_leaks)
        if not cheap_pass:
            self.funnel.mark("capability_rejected")
            return self.validator.validate(candidate, spec, semantic_recoverable=False, naturalness_pass=False), trace

        semantic_recoverable = True
        if spec.require_open_schema:
            if semantic_judge is None:
                semantic_recoverable = False
            else:
                self.funnel.mark("semantic_recoverability_calls")
                semantic_recoverable = bool(semantic_judge(candidate))
            open_result = self.validator.open_schema(candidate, semantic_recoverable)
            trace.add("open_schema", "PASS" if open_result.passed else "FAIL", reasons=list(open_result.reasons))
            if not open_result.passed:
                self.funnel.mark("capability_rejected")
                return self.validator.validate(candidate, spec, semantic_recoverable=semantic_recoverable, naturalness_pass=False), trace

        self.funnel.mark("naturalness_calls")
        naturalness = naturalness_judge(candidate)
        candidate.naturalness_result = naturalness
        naturalness_pass = naturalness.get("status") in {"PASS", "WARNING"}
        if not naturalness_pass:
            self.funnel.mark("naturalness_rejected")
        result = self.validator.validate(candidate, spec, semantic_recoverable=semantic_recoverable, naturalness_pass=naturalness_pass)
        if result.accepted:
            self.funnel.mark("final_accepted")
        trace.add("final", result.profile.final_status, reasons=result.rejection_reasons)
        return result, trace


def extreme_generation_contract(recipe: ExtremeRecipe) -> dict[str, Any]:
    """Task-specific contract; it does not alter the frozen Base prompt."""
    common = {
        "preserve_source_values": True,
        "return_json_only": True,
        "required_keys": ["extreme_text", "evidence", "distractors", "difficulty_factors"],
        "forbid_gold_invention": True,
    }
    recipe_rules = {
        ExtremeRecipe.OPEN_SCHEMA_HARD: ["target_fields_at_least_2", "instruction_is_generated_separately"],
        ExtremeRecipe.LONG_DISTANCE_BINDING: ["evidence_across_at_least_3_sentences", "target_sentence_distance_at_least_2"],
        ExtremeRecipe.MULTI_RECORD_BINDING: ["records_at_least_2", "record_identity_must_be_explicit"],
        ExtremeRecipe.COMPOSITE_HARD: ["open_schema_and_retrieve", "at_least_3_difficulty_factors"],
    }
    return {**common, "recipe": recipe.value, "rules": recipe_rules[recipe]}
