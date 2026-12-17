"""Conservative selector validation; no claim of free-form equivalence."""
import json
import re


class InstructionValidator:
    def validate(self, instruction, spec):
        from reverseie.core.contracts.selection import SelectionSpec, full_selection
        spec = spec if isinstance(spec, SelectionSpec) else full_selection(spec)
        if spec.target_selectors:
            from .task_spec import subset_scope_instruction
            suffix = next((subset_scope_instruction(spec, language) for language in ("en", "zh")
                           if instruction.endswith(subset_scope_instruction(spec, language))), None)
            if suffix is None:
                return ["TASK_SELECTOR_EXPRESSION_INVALID"]
            prefix = instruction[:-len(suffix)]
            if re.search(r"\b\w+\s*=|(?:all|every)\s+records|所有记录", prefix, re.I):
                return ["TASK_SCOPE_CONFLICT"]
            return []
        if spec.all_records:
            return [] if re.search(r"(?:all|every)\s+(?:records?|products?)|\u6240\u6709\u8bb0\u5f55", instruction, re.I) else ["TASK_ALL_RECORDS_MISSING"]
        if not spec.constraints:
            return ["TASK_SELECTOR_MISSING"]
        errors=[]
        allowed = {c.field: c.value for c in spec.constraints}
        for match in re.finditer(r'\b([A-Za-z_]\w*)\s*=\s*("[^"\n]*"|\S+)', instruction):
            field, literal = match.groups()
            try:
                value = json.loads(literal.rstrip(";."))
            except ValueError:
                value = literal.rstrip(";.")
            if field not in allowed or value != allowed[field]:
                errors.append("TASK_SELECTOR_UNAUTHORIZED:" + field)
        for constraint in spec.constraints:
            field, value = constraint.field, constraint.value
            literal=json.dumps(value,ensure_ascii=False)
            if field + " = " + literal not in instruction:
                # Accept explicit field value wording, with token boundaries.
                pattern=r"(?<!\w)"+re.escape(field)+r"\s+"+re.escape(str(value))+r"(?!\w)"
                if not re.search(pattern,instruction): errors.append("TASK_SELECTOR_MISSING:"+field)
        if re.search(r"(?:all|every)\s+records",instruction,re.I):
            errors.append("TASK_SCOPE_CONFLICT")
        return errors
