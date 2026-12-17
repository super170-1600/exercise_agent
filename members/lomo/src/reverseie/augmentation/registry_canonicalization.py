"""Matched, lineage-bound registry realization. No source or parent mutation."""
from copy import deepcopy
from hashlib import sha256
import json
import re

from reverseie.complexity.observable_gold import parse_gold
from reverseie.complexity.observable_matching import numeric_value, value_matches
from .schema_canonicalization import contains_field
from .expression_pool.registry import SchemaExpressionRegistry
from reverseie.complexity.contracts import ObservableSample
from reverseie.complexity.schema_expression import SCOPE_SUFFIX, expression_provenance


def equal_value(left, right) -> bool:
    return left == right or (numeric_value(left) is not None and numeric_value(left) == numeric_value(right))


def literal_spans(text: str, value) -> list[dict]:
    """Retain existing value surfaces; case-only category rendering is permitted."""
    matches = value_matches(text, value)
    if not matches and isinstance(value, str):
        matches = [{"start": m.start(), "end": m.end(), "text": m[0]}
                   for m in re.finditer(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text, re.I)]
    return matches


class RegistryCanonicalizationController:
    def __init__(self, registry: SchemaExpressionRegistry):
        self.registry = registry

    def _binding(self, parent, field):
        table = parse_gold(parent.gold_answer)
        if len(table.rows) != 1 or field not in table.fields:
            raise ValueError("registry_single_record_target_required")
        facts = [f for f in parent.gold_lineage if f.get("canonical_field") == field]
        if len(facts) != 1 or not equal_value(facts[0]["value"], table.rows[0][field]):
            raise ValueError("schema_expression_binding_unavailable")
        fact = facts[0]
        self.registry.validate_value(parent.domain, field, fact["value"])
        quote = fact.get("evidence", "")
        text = parent.canonical_text
        if not quote or text.count(quote) != 1:
            raise ValueError("schema_expression_binding_unavailable")
        local_values = literal_spans(quote, fact["value"])
        if len(local_values) != 1:
            raise ValueError("schema_target_value_surface_unavailable")
        offset = text.index(quote)
        value_start = offset + local_values[0]["start"]
        surface = local_values[0]["text"]
        if not any(m["start"] == value_start and m["end"] == value_start + len(surface)
                   for m in literal_spans(text, fact["value"])):
            raise ValueError("schema_target_value_surface_unavailable")
        entry = self.registry.entry(parent.domain, field)
        found = set()
        for form in entry["source_forms"]:
            if "{entity}" in form:
                continue  # No implicit entity inference in this controller.
            literal = form.format(value=surface, unit=entry["unit"])
            for match in re.finditer(re.escape(literal), text, re.I):
                if match.start() <= value_start and value_start + len(surface) <= match.end():
                    found.add((match.start(), match.end()))
        if len(found) != 1:
            raise ValueError("schema_expression_binding_unavailable")
        start, end = next(iter(found))
        # Other Gold evidence must be uniquely located and untouched. Numeric-only
        # or shared evidence cannot authorize an edit to a different fact.
        for other in parent.gold_lineage:
            if other is fact:
                continue
            evidence = other.get("evidence", "")
            if not evidence or text.count(evidence) != 1:
                raise ValueError("schema_other_evidence_unavailable")
            a = text.index(evidence)
            if a < end and start < a + len(evidence):
                raise ValueError("schema_shared_evidence_edit_forbidden")
        return start, end, surface, fact

    def generate(self, parent, field: str, *, seed: int = 0, instruction_mode: str = "explicit") -> list[dict]:
        """Atomically return all three levels, or reject the entire triplet.

        Instruction mode is held fixed across a triplet to avoid a scope confound.
        Callers can prioritize open-schema parents; fixed parents never become open.
        """
        if instruction_mode not in {"open", "explicit"}:
            raise ValueError("registry_invalid_instruction_mode")
        if instruction_mode == "open" and parent.header_mode not in {"open", "open_header"}:
            raise ValueError("schema_open_scope_not_preserved")
        if self.registry.coverage_gate(parent.domain, field)["status"] != "ready":
            raise ValueError("registry_field_not_ready")
        start, end, surface, fact = self._binding(parent, field)
        table = parse_gold(parent.gold_answer)
        expected_fields = set(table.fields)
        if expected_fields != {f["canonical_field"] for f in parent.gold_lineage}:
            raise ValueError("schema_incomplete_gold_lineage")
        if (len(parent.gold_lineage) != len(expected_fields) or
                len({f.get("record_key") for f in parent.gold_lineage}) != 1 or
                any(not equal_value(f["value"], table.rows[0][f["canonical_field"]])
                    for f in parent.gold_lineage)):
            raise ValueError("schema_gold_lineage_mismatch")
        triplet_id = "CS-" + sha256((parent.task_view_id + "|" + field + "|" + str(seed)).encode()).hexdigest()[:20]
        output = []
        for level in ("low", "mid", "high"):
            rendered, expression = self.registry.render(parent.domain, field, level, surface, index=seed)
            text = parent.canonical_text[:start] + rendered + parent.canonical_text[end:]
            if text == parent.canonical_text:
                raise ValueError("schema_expression_no_safe_change")
            if level == "high" and any(contains_field(text, f) for f in table.fields):
                raise ValueError("schema_text_canonical_leakage")
            if instruction_mode == "open":
                instruction = "Extract the relevant structured information from the text."
            else:
                phrase = (self.registry.entry(parent.domain, field)["mid"]["expressions"][seed % 2]
                          if level == "high" else expression)
                names = [phrase if f == field else f for f in table.fields]
                instruction = "Extract only " + ", ".join(names) + "."
            if parent.serializer in {"markdown", "markdown_table"}:
                formatting = "a Markdown table"
            elif parent.serializer in {"json_table", "columns_rows_json"}:
                formatting = "a JSON object with columns and rows"
            elif parent.serializer == "direct_json_object":
                formatting = "a JSON object"
            else:
                raise ValueError("registry_unsupported_serializer")
            instruction += " Use canonical field names and return " + formatting + "."
            if instruction_mode == "open" and any(contains_field(instruction, f) for f in table.fields):
                raise ValueError("schema_instruction_canonical_leakage")
            # Preserve the existing, recognisable selector suffix byte-for-byte.
            # Unrecognised scope is not certified by a hardcoded True flag.
            suffix = SCOPE_SUFFIX.search(parent.instruction)
            if suffix:
                instruction += " " + suffix[0]
            selection = parent.audit_metadata.get("selection_spec")
            task_spec = parent.audit_metadata.get("task_spec") or {}
            has_scope = bool(selection or task_spec.get("target_selector") or
                             task_spec.get("target_selectors") or "=" in parent.instruction)
            scope_preserved = bool(suffix) or not has_scope
            # Untouched evidence protects all nonedited values, including lexical
            # numbers such as 'six'. The edited value surface is copied exactly.
            if surface not in rendered:
                raise ValueError("schema_gold_value_not_preserved")
            entry = self.registry.entry(parent.domain, field)
            if entry["unit"] and entry["unit"] not in rendered:
                raise ValueError("registry_unit_lost")
            expressions = [{"canonical_field": field, "requested_tier": level,
                "actual_tier": level, "expression": expression, "location": "input",
                "start": start, "end": start + len(rendered), "surface": rendered,
                "realization": "template", "value_surface": surface}]
            if instruction_mode == "explicit":
                phrase_start = instruction.index(phrase)
                expressions.append({"canonical_field": field, "requested_tier": level,
                    "actual_tier": "mid" if level == "high" else level,
                    "expression": phrase, "location": "instruction", "start": phrase_start,
                    "end": phrase_start + len(phrase), "surface": phrase, "realization": "phrase"})
            header = "open_header" if instruction_mode == "open" else "fixed_header"
            task = ObservableSample(text, instruction, deepcopy(parent.gold_answer), parent.domain, header)
            output.append({"parent_id": parent.task_view_id,
                "triplet_id": triplet_id, "domain": parent.domain, "canonical_field": field,
                "cs_level": level, "instruction_mode": instruction_mode,
                "surface_type": "semantic_template" if level == "high" else "explicit_phrase",
                "surface_expression": expression, "text": text, "instruction": instruction,
                "original_text": parent.canonical_text, "original_instruction": parent.instruction,
                "gold": deepcopy(parent.gold_answer), "target_value": deepcopy(fact["value"]),
                "value_surface": surface, "unit": entry["unit"], "seed": seed,
                "registry_sha256": self.registry.digest,
                "header_mode": header,
                "schema_expression_provenance": expression_provenance(
                    task, self.registry, expressions, scope_preserved=scope_preserved),
                "binding": deepcopy(fact), "edit": {"start": start, "end": end,
                    "before": parent.canonical_text[start:end], "after": rendered},
                "qc": {"gold_unchanged": True, "other_evidence_untouched": True,
                       "scope_preserved": scope_preserved,
                       "scope_reason": "selector_suffix_preserved" if suffix else
                           "no_declared_selector" if scope_preserved else "selector_scope_unverified",
                       "difficulty": "recipe_only_model_sensitivity_unverified"}})
        return output

    def validate_triplet(self, parent, rows: list[dict]) -> None:
        if len(rows) != 3:
            raise ValueError("registry_incomplete_triplet")
        expected = self.generate(parent, rows[0]["canonical_field"], seed=rows[0]["seed"],
                                 instruction_mode=rows[0]["instruction_mode"])
        if rows != expected:
            raise ValueError("registry_triplet_invariant_failed")
