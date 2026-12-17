"""Conservative, offline schema-expression edits bound to Base Gold lineage.

Rules reference existing bags; they are an allowlist, not an expression store.
Only a single field label (and a reviewed high-level predicate) is edited.
All surrounding text, units, values and Gold remain untouched.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import random
import re
from typing import Any

from reverseie.core import TaskPair
from reverseie.augmentation.expression_pool import SchemaMapper
from reverseie.complexity.observable_gold import parse_gold
from reverseie.complexity.observable_matching import value_matches


def contains_field(text: str, field: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(field) + r"(?!\w)", text, re.I))


@dataclass(frozen=True)
class SchemaAugmentedPair:
    parent_id: str
    canonical_fields: list[str]
    original_text: str
    original_instruction: str
    text: str
    instruction: str
    gold: Any
    schema_mappings: list[dict]
    difficulty: str
    augmentation_mode: str
    domain: str
    seed: int
    audit: dict
    asset_type: str = "schema_augmented"
    complexity_axis: str = "C_S"

    def to_dict(self) -> dict:
        return asdict(self)


class SchemaCanonicalizationController:
    def __init__(self, schema_mapper: SchemaMapper, rules: dict):
        self.mapper = schema_mapper
        self.rules = deepcopy(rules)

    def augment(self, parent: TaskPair, canonical_fields: list[str], *,
                difficulty: str, seed: int, augmentation_mode: str) -> SchemaAugmentedPair:
        result = self._render(parent, canonical_fields, difficulty=difficulty, seed=seed,
                              augmentation_mode=augmentation_mode)
        self.validate(parent, result)
        return result

    def _render(self, parent: TaskPair, canonical_fields: list[str], *,
                difficulty: str, seed: int, augmentation_mode: str) -> SchemaAugmentedPair:
        if difficulty not in {"low", "mid", "high"}:
            raise ValueError("invalid_schema_difficulty")
        if augmentation_mode not in {"explicit_paraphrase", "open_schema"}:
            raise ValueError("invalid_schema_augmentation_mode")
        if augmentation_mode == "open_schema" and parent.header_mode not in {"open", "open_header"}:
            raise ValueError("schema_open_scope_not_preserved")
        if len(canonical_fields) != 1:
            raise ValueError("schema_smoke_requires_one_edited_field")
        field = canonical_fields[0]
        table = parse_gold(parent.gold_answer)
        if len(table.rows) != 1 or field not in table.fields:
            raise ValueError("schema_expression_binding_unavailable")
        facts = [f for f in parent.gold_lineage if f.get("canonical_field") == field]
        if len(facts) != 1 or str(facts[0].get("value")) != str(table.rows[0][field]):
            # Numeric serializers may render 5.0 as 5; Python equality is safe here.
            if len(facts) != 1 or facts[0].get("value") != table.rows[0][field]:
                raise ValueError("schema_expression_binding_unavailable")
        fact = facts[0]
        quote = fact.get("evidence", "")
        text = parent.canonical_text
        if not quote or text.count(quote) != 1:
            raise ValueError("schema_expression_binding_unavailable")
        rule = self.rules.get(field, {})
        values = value_matches(quote, fact["value"])
        if len(values) != 1:
            raise ValueError("schema_expression_binding_unavailable")
        value = values[0]
        prefix = quote[:value["start"]]
        suffix = quote[value["end"]:]
        if suffix not in rule.get("suffixes", ["", "%"]):
            raise ValueError("schema_expression_binding_unavailable")
        binding = None
        for label in rule.get("source_labels", []):
            for connector in (" is ", " was ", " are ", " of ", " at ", " reached "):
                if prefix.casefold() == (label + connector).casefold():
                    binding = (label, connector)
        if binding is None:
            raise ValueError("schema_expression_binding_unavailable")
        label, connector = binding
        expressions = list(rule.get(difficulty, []))
        rng = random.Random(seed)
        rng.shuffle(expressions)
        if not expressions:
            raise ValueError("schema_expression_difficulty_unavailable")
        # Invalid configured expressions are errors, never silently guessed/fixed.
        if any(self.mapper.resolve(e) != field for e in expressions):
            raise ValueError("schema_expression_roundtrip_failed")
        start = text.index(quote)
        candidates = []
        for surface in expressions:
            if difficulty != "low" and surface == field:
                continue
            new_connector = rule.get("predicate_agreement", {}).get(surface, {}).get(connector, connector)
            if difficulty == "high":
                new_connector = rule.get("high_predicates", {}).get(connector)
                if new_connector is None or text[max(0, start - 3):start].lower() in {" a ", "an "}:
                    continue
            replacement = surface + new_connector
            if replacement != prefix:
                candidates.append((surface, replacement))
        if not candidates:
            raise ValueError("schema_expression_no_safe_change")
        surface, replacement = candidates[0]
        end = start + value["start"]
        augmented = text[:start] + replacement + text[end:]
        fields = list(table.fields)
        if augmentation_mode == "open_schema":
            instruction = "Extract the relevant structured information from the text."
        else:
            labels = [surface if f == field else parent.surface_schema.get(f, f) for f in fields]
            instruction = "Extract " + ", ".join(labels) + "."
        instruction += " Return canonical field names in the original output format."
        # Standalone format instruction must not depend on an unseen parent prompt.
        instruction = instruction.replace("the original output format", "a Markdown table" if
                                          "markdown" in parent.serializer else "JSON")
        result = SchemaAugmentedPair(
            parent.task_view_id, fields, text, parent.instruction, augmented, instruction,
            deepcopy(parent.gold_answer), [{"canonical": field, "surface": surface}],
            difficulty, augmentation_mode, parent.domain, seed,
            {"edit": {"start": start, "end": end, "before": prefix, "after": replacement},
             "binding": deepcopy(fact), "reference_sha256": self.mapper.source_sha256,
             "rules_sha256": sha256(json.dumps(self.rules, sort_keys=True).encode()).hexdigest(),
             "difficulty_is": "generation_recipe_not_measured_complexity"})
        return result

    def validate(self, parent: TaskPair, result: SchemaAugmentedPair) -> None:
        if result.gold != parent.gold_answer or parse_gold(result.gold) != parse_gold(parent.gold_answer):
            raise ValueError("schema_gold_invariant_failed")
        fields = list(parse_gold(parent.gold_answer).fields)
        if result.canonical_fields != fields:
            raise ValueError("schema_gold_invariant_failed")
        for mapping in result.schema_mappings:
            if self.mapper.resolve(mapping["surface"]) != mapping["canonical"]:
                raise ValueError("schema_expression_roundtrip_failed")
        if result.augmentation_mode == "open_schema" and any(contains_field(result.instruction, f) for f in fields):
            raise ValueError("schema_instruction_canonical_leakage")
        if result.difficulty == "high" and any(contains_field(result.text, f) for f in fields):
            raise ValueError("schema_text_canonical_leakage")
        for row in parse_gold(parent.gold_answer).rows:
            for value in row.values():
                before = value_matches(parent.canonical_text, value)
                after = value_matches(result.text, value)
                if not before or [v["text"] for v in before] != [v["text"] for v in after]:
                    raise ValueError("schema_gold_value_not_preserved")
        edit = result.audit["edit"]
        if (parent.canonical_text[edit["start"]:edit["end"]] != edit["before"] or
                result.text != parent.canonical_text[:edit["start"]] + edit["after"] + parent.canonical_text[edit["end"]:]):
            raise ValueError("schema_uncontrolled_text_change")
        # The only permitted changed span is the verified label/predicate prefix.
        if result.text == parent.canonical_text:
            raise ValueError("schema_expression_no_safe_change")
        if len(result.schema_mappings) != 1:
            raise ValueError("schema_expression_roundtrip_failed")
        expected = self._render(parent, [result.schema_mappings[0]["canonical"]],
                                difficulty=result.difficulty, seed=result.seed,
                                augmentation_mode=result.augmentation_mode)
        if result != expected:
            raise ValueError("schema_uncontrolled_text_change")
