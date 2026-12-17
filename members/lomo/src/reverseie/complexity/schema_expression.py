"""Bound Registry expression evidence; no inference from lexical difficulty."""
from hashlib import sha256
import json
import re
from typing import Any

PROVENANCE_VERSION = "schema-expression-provenance-1"
DEFINITION_VERSION = "registry-expression-tier-1"
TIER_LEVELS = {"canonical": 0, "low": 1, "mid": 2, "high": 3}
SCOPE_SUFFIX = re.compile(r"(?:Extract only the record where\s|仅提取满足\s).*$", re.I | re.S)


def instruction_schema_text(instruction: str) -> str:
    """Known selector suffixes are not explicit output schema declarations."""
    match = SCOPE_SUFFIX.search(instruction)
    return instruction[:match.start()] if match else instruction


def task_digest(task) -> str:
    from reverseie.dataset.exporting.observable import observable_sample
    task = observable_sample(task)
    content = [task.input, task.instruction, task.gold, task.domain, task.header_mode]
    return sha256(json.dumps(content, ensure_ascii=False, sort_keys=True,
                             allow_nan=False).encode("utf8")).hexdigest()


def expression_provenance(task, registry, fields: list[dict], *, scope_preserved: bool) -> dict:
    return {"version": PROVENANCE_VERSION, "registry_sha256": registry.digest,
            "visible_task_sha256": task_digest(task), "domain": task.domain,
            "scope_preserved": scope_preserved, "fields": fields}


def validate_expression(task, registry, mapper, item: dict[str, Any]) -> str | None:
    """Replay a declared realization against the frozen Registry and final span."""
    field, tier = item.get("canonical_field"), item.get("actual_tier")
    expression = item.get("expression")
    if not isinstance(tier, str) or tier not in TIER_LEVELS:
        return "schema_expression_tier_missing"
    if not isinstance(expression, str) or not expression:
        return "schema_expression_provenance_invalid"
    location = item.get("location")
    if not isinstance(location, str) or location not in {"input", "instruction"}:
        return "schema_expression_provenance_invalid"
    text = task.input if location == "input" else instruction_schema_text(task.instruction)
    start, end = item.get("start"), item.get("end")
    if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text)
            or text[start:end] != item.get("surface")):
        return "schema_expression_span_mismatch"
    if tier == "canonical":
        if expression != field or item["surface"] != field or mapper.resolve(expression) != field:
            return "schema_expression_mapping_ambiguous"
        return None
    if registry is None:
        return "missing_schema_registry_reference"
    if not registry.has_field(task.domain, field):
        return "schema_expression_registry_field_missing"
    entry = registry.entry(task.domain, field)
    candidates = registry.expression_candidates(task.domain, expression)
    if candidates != (field,):
        return "schema_expression_mapping_ambiguous"
    choices = entry[tier]["templates" if tier == "high" else "expressions"]
    if expression not in choices:
        return "schema_expression_tier_mismatch"
    if tier != "high" and mapper.resolve(expression) != field:
        return "schema_expression_mapping_ambiguous"
    if item.get("realization") == "phrase" and tier != "high":
        rendered = expression
    elif item.get("realization") == "template":
        value = item.get("value_surface")
        if not isinstance(value, str) or not value:
            return "schema_expression_provenance_invalid"
        from .observable_gold import parse_gold
        from .observable_matching import numeric_value
        gold_values = [row.get(field) for row in parse_gold(task.gold).rows]
        if not any(str(v).casefold() == value.casefold() or
                   (numeric_value(v) is not None and numeric_value(v) == numeric_value(value))
                   for v in gold_values):
            return "schema_expression_gold_mismatch"
        try:
            registry.validate_value(task.domain, field, value)
            template = expression if tier == "high" else entry["explicit_template"]
            if "{entity}" in template and not item.get("entity"):
                return "schema_expression_provenance_invalid"
            rendered = template.format(value=value, unit=entry["unit"],
                                       expression=expression, entity=item.get("entity"))
        except (ValueError, KeyError, TypeError):
            return "schema_expression_provenance_invalid"
    else:
        return "schema_expression_provenance_invalid"
    return None if rendered == item["surface"] else "schema_expression_realization_mismatch"
