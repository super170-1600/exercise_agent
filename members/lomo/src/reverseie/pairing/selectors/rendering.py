"""Re-render a selected instruction after Fusion candidates are fixed."""
from copy import deepcopy

from reverseie.core.contracts.selection import SelectionSpec
from reverseie.pairing.tasks.llm_instruction_generator import (
    InstructionContract, LLMFirstInstructionGenerator,
)
from reverseie.task import TaskSpecification, InstructionValidator
from . import SelectorPolicy, validate_selection


def select_pair_instruction(pair, context, policy="reduced_selector", generator=None):
    spec = TaskSpecification.from_pair(pair)
    spec.validate_pair(pair, context.target_records)
    target = context.target_records if len(spec.target_records) > 1 else context.target_records[spec.target_records[0]]
    selection = SelectorPolicy(policy).select(spec, target, context.context_records)
    if selection.target_selectors:
        selection.validate_targets(context.target_records, context.context_records)
    elif selection.all_records:
        if context.context_records:
            raise ValueError("SELECTION_ALL_RECORDS_WITH_DISTRACTORS")
    else:
        validate_selection(selection, target, context.context_records)
    if selection.policy == "full_selector" and not InstructionValidator().validate(pair.instruction, selection):
        selected = deepcopy(pair)
        selected.audit_metadata["selection_spec"] = selection.to_dict()
        return selected
    contract = InstructionContract(
        "information_extraction", tuple(pair.selected_canonical_fields),
        {canonical: surface for surface, canonical in pair.surface_schema.items()},
        pair.header_type, pair.serializer, pair.instruction_language, pair.domain,
        selection_spec=selection,
    )
    renderer = generator or LLMFirstInstructionGenerator(None)
    result = renderer.generate(
        contract, gold_values=tuple(v for row in context.target_records.values() for v in row.values()), intent="operational record",
        variant_index=pair.audit_metadata.get("instruction_variant", 0),
    )
    if InstructionValidator().validate(result.instruction, selection):
        raise ValueError("SELECTION_INSTRUCTION_INVALID")
    selected = deepcopy(pair)
    selected.instruction = result.instruction
    selected.instruction_fallback_used = result.fallback_used
    selected.audit_metadata.update({
        "selection_spec": selection.to_dict(),
        "instruction_source": result.source,
        "instruction_attempts": result.attempts,
        "instruction_style": result.style,
        "instruction_validation_status": result.validation_status,
        "instruction_validation_errors": list(result.validation_errors),
        "instruction_generator_version": result.generator_version,
        "fallback_reason": ("INSTRUCTION_TEMPLATE_SAFE_MODE" if not result.attempts
                            else "INSTRUCTION_LLM_VALIDATION_FAILED") if result.fallback_used else None,
    })
    return selected


def validate_pair_selection(pair, context):
    value = pair.audit_metadata.get("selection_spec")
    if value is None:
        return
    selection = SelectionSpec.from_dict(value)
    spec = TaskSpecification.from_pair(pair)
    if selection.target_selectors:
        from reverseie.core.contracts.selection import full_selection
        if selection.target_selectors != full_selection(spec).target_selectors:
            raise ValueError("SELECTION_IDENTITY_CONFLICT")
        selection.validate_targets(context.target_records, context.context_records)
        if InstructionValidator().validate(pair.instruction, selection):
            raise ValueError("SELECTION_INSTRUCTION_INVALID")
        return
    if selection.all_records:
        if spec.extraction_scope != "all_records" or context.context_records:
            raise ValueError("SELECTION_ALL_RECORDS_WITH_DISTRACTORS")
        if InstructionValidator().validate(pair.instruction, selection):
            raise ValueError("SELECTION_INSTRUCTION_INVALID")
        return
    target = context.target_records[spec.target_records[0]]
    if any(c.field not in spec.target_selector or spec.target_selector[c.field] != c.value
           for c in selection.constraints):
        raise ValueError("SELECTION_IDENTITY_CONFLICT")
    validate_selection(selection, target, context.context_records)
    if InstructionValidator().validate(pair.instruction, selection):
        raise ValueError("SELECTION_INSTRUCTION_INVALID")


def validate_selector_evidence(pair, *, input_text=None):
    """Check constraint values in the final model-visible passage."""
    from reverseie.core import Fact
    from reverseie.quality import EvidenceChecker
    selection = SelectionSpec.from_dict(pair.audit_metadata["selection_spec"])
    for constraint in selection.all_constraints:
        fact = Fact("selector", "target", constraint.field, constraint.value, str(constraint.value))
        if not EvidenceChecker().is_supported(pair.canonical_text if input_text is None else input_text, fact):
            raise ValueError("SELECTION_INPUT_EVIDENCE_MISSING")
