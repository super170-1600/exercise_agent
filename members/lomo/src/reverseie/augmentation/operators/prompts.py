from __future__ import annotations

import json

from reverseie.core import CanonicalSample
from .operators import ComplexityOperator

SYSTEM_PROMPT = """You execute a specified structural rewrite operation. Preserve every factual value exactly.
Do not omit any fact. Do not alter any factual value. Do not introduce new facts.
Avoid repetitive clause templates. Do not repeatedly use while, which, and, or that to simulate complexity.
Do not express every field as 'field name + is/was + value'. Keep the result natural and coherent.
All required target values must remain explicitly recoverable. Preserve the source language.
Every token matching [[...]] is an immutable factual placeholder. Preserve every placeholder exactly and include it exactly once unless the input itself requires repetition. Never modify, translate, split, or replace characters inside a placeholder, and never invent a placeholder.
Return strict JSON only, with one key named candidates containing an array of rewritten text strings."""

OPERATOR_INSTRUCTIONS = {
    ComplexityOperator.TARGET_DISTANCE: "Increase dependency distance among required values or between values and their descriptions through genuine grammatical structure, not filler adjectives.",
    ComplexityOperator.CROSS_CLAUSE: "Distribute required values across clauses or sentences, while keeping every Gold value explicitly present; do not replace values only with pronouns or aliases.",
    ComplexityOperator.INFORMATION_REORDER: "Change the order in which facts appear so it differs from the supplied field order, without dropping, changing, or duplicating facts.",
    ComplexityOperator.NESTED_CLAUSE: "Use a natural relative, embedded, or appositive clause to increase dependency depth; avoid repeated connector templates.",
}

DIFFICULTY_STRATEGIES = {
    "candidate_competition": "Use only existing facts to create semantically plausible competing values of the same type. Give every value a meaningful role and keep the Gold uniquely identifiable. Never invent a number, date, state, or entity.",
    "cue_obscurity": "Avoid a mechanical canonical-field-name to Gold-value statement. Express the field meaning naturally while keeping the Gold explicitly recoverable.",
    "evidence_dispersion": "Distribute the evidence that identifies the correct Gold across clauses or sentences, without omitting facts or making the answer ambiguous.",
    "relation_binding": "For multiple records or entities, reorganize presentation so entity-field-value binding requires context, while preserving every original binding exactly.",
    "state_temporal_resolution": "When existing facts already contain meaningful state or temporal alternatives, distinguish previous/current, initial/final, planned/actual, or requested/approved roles. Never invent a new state or his" "tory.",
}

EXTRACTION_AWARE_SYSTEM_PROMPT = """You execute a specified structural rewrite operation while preserving the complete factual content.
Your goal is NOT merely to make the text longer or syntactically decorative. Create a natural passage that preserves every original fact, follows the assigned structural operator, and, when safely applicable, uses one or two extraction-difficulty strategies so extraction requires contextual reasoning while the Gold remains uniquely recoverable.
Structural complexity alone is NOT sufficient. Do not invent facts, values, dates, amounts, states, histories, entities, or distractors. Difficulty must come only from facts already present in the input.
Preserve every factual value exactly. Do not omit, alter, swap across records, or duplicate facts. Preserve the source language. Every required Gold value must remain explicit.
Avoid repetitive while/which/although templates, decorative relative clauses, long field-is-value enumerations, and pseudo-complexity.
Bad: 'The record, which was reviewed carefully, showed that the balance amount was VALUE.' The added clause does not make extraction harder.
Bad: 'The statement date was X, the account number was Y, the balance amount was Z, and the branch was A.' This is only a field list.
Bad: 'while A..., while B..., while C...' This is a repeated template.
Every [[...]] placeholder, if present, is immutable and must appear exactly as supplied. Never invent, modify, translate, split, or replace a placeholder.
Return strict JSON only. Self-reported strategy use and recoverability are audit information, not validation."""


def build_prompt(sample: CanonicalSample, operator: ComplexityOperator, gold_values: list[str], num_candidates: int) -> tuple[str, str]:
    payload = {
        "operation": operator.value, "operation_instruction": OPERATOR_INSTRUCTIONS[operator],
        "source_language": sample.metadata.get("language"), "original_text": sample.source_text,
        "required_gold_values": gold_values, "gold_answer": sample.target,
        "num_candidates": num_candidates,
        "output_contract": {"candidates": [f"exactly {num_candidates} rewritten text strings"]},
    }
    return SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False)


def build_extraction_aware_prompt(sample: CanonicalSample, operator: ComplexityOperator, gold_values: list[str], num_candidates: int) -> tuple[str, str]:
    candidate_schema = {"text": "rewritten passage", "applied_structural_operator": operator.value, "selected_difficulty_strategies": ["one or two library keys"], "difficulty_rationale": "brief factual explanation", "gold_uniquely_recoverable": True}
    payload = {
        "assigned_structural_operator": operator.value,
        "structural_instruction": OPERATOR_INSTRUCTIONS[operator],
        "difficulty_strategy_library": DIFFICULTY_STRATEGIES,
        "strategy_rules": ["Before choosing a strategy, inspect whether the existing facts actually support that strategy.", "Select one or two applicable strategies.", "Do NOT choose candidate_competition unless the original facts already contain multiple plausible same-type or field-compatible values.", "Do NOT choose relation_binding unless multiple entities, records, or value bindings exist.", "Do NOT choose state_temporal_resolution unless the original facts contain meaningful date, state, or order relations.", "cue_obscurity and evidence_dispersion can be used more generally.", "Do not force a strategy that requires a new fact."],
        "source_language": sample.metadata.get("language"), "original_text": sample.source_text,
        "required_gold_values": gold_values, "gold_answer": sample.target,
        "num_candidates": num_candidates,
        "output_contract": {"required_candidate_count": num_candidates, "candidates": [dict(candidate_schema) for _ in range(num_candidates)]},
    }
    return EXTRACTION_AWARE_SYSTEM_PROMPT, json.dumps(payload, ensure_ascii=False)


def build_schema_retry_prompt(original_user_prompt: str, invalid_response: str, num_candidates: int) -> tuple[str, str]:
    system = f"""Your previous response did not contain exactly {num_candidates} candidates.
Return exactly {num_candidates} complete candidates in the required JSON schema.
Do not add explanations outside JSON. Do not duplicate candidates."""
    user = json.dumps({"original_request": json.loads(original_user_prompt), "previous_invalid_response": invalid_response, "required_candidate_count": num_candidates}, ensure_ascii=False)
    return system, user
