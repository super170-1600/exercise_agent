"""Compose positive Fusion tasks from existing Base assets, without Base generation."""
from copy import deepcopy
import hashlib
import json
import random

from reverseie.core import TaskPair
from reverseie.core.contracts.selection import full_selection
from reverseie.pairing.serializers import default_registry
from reverseie.task import TaskSpecification, scope_instruction
from .scenarios.competition import build_context


def sample_count(value, rng, *, minimum, name):
    if isinstance(value, dict) and set(value) == {"min", "max"}:
        low, high = value["min"], value["max"]
    else:
        low = high = value
    if (any(isinstance(v, bool) or not isinstance(v, int) for v in (low, high))
            or low < minimum or high < low):
        raise ValueError("FUSION_" + name.upper() + "_INVALID")
    return rng.randint(low, high) if low != high else low


def build_fusion_task(base_pairs, source_table, config=None, *, random_seed=0):
    """Return a production TaskPair and FusionContext using configured cardinalities.

    Base pairs are a candidate pool. Gold comes only from their source-verified
    lineage, never from distractors. Configured fields/serializer are explicit;
    absent overrides preserve the first parent schema and serialization.
    """
    config = config or {}
    rng = random.Random(random_seed)
    n = sample_count(config.get("target_count", 1), rng, minimum=1, name="target_count")
    m = sample_count(config.get("competition_count", 2), rng, minimum=0, name="competition_count")
    unique = {}
    for pair in base_pairs:
        spec = TaskSpecification.from_pair(pair)
        if len(spec.target_records) != 1:
            raise ValueError("FUSION_PARENT_REQUIRES_SINGLE_TARGET")
        unique.setdefault(spec.target_records[0], pair)
    if len(unique) < n:
        raise ValueError("FUSION_TARGET_POOL_INSUFFICIENT")
    parents = list(unique.values())[:1] if n == 1 else rng.sample(list(unique.values()), n)
    first = parents[0]
    if any((p.domain, p.language, p.instruction_language) !=
           (first.domain, first.language, first.instruction_language) for p in parents):
        raise ValueError("FUSION_PARENT_TASK_INCOMPATIBLE")
    fields = list(config.get("selected_fields", first.selected_canonical_fields))
    if not fields or len(set(fields)) != len(fields):
        raise ValueError("FUSION_SELECTED_FIELD_MISSING")
    aliases = {v: k for k, v in first.surface_schema.items()}
    if not set(fields) <= set(aliases):
        raise ValueError("FUSION_PARENT_FIELDS_MISSING")
    schema = {aliases[field]: field for field in fields}
    serializer = config.get("serializer", first.serializer)
    if serializer not in default_registry.format_ids:
        raise ValueError("FUSION_SERIALIZER_UNSUPPORTED")
    if n > 1 and serializer == "direct_json_object":
        raise ValueError("FUSION_SERIALIZER_REQUIRES_SINGLE_TARGET:direct_json_object")
    targets, selectors, lineage = {}, {}, []
    for parent in parents:
        spec = TaskSpecification.from_pair(parent)
        key = spec.target_records[0]
        matches = [row for row in source_table if row.get("_record_key") == key]
        if len(matches) != 1:
            raise ValueError("FUSION_SOURCE_RECORD_KEY_NOT_UNIQUE")
        row = matches[0]
        spec.validate_pair(parent, {key: row})
        targets[key] = row
        selector_fields = config.get("selector_fields")
        selector = ({field: row[field] for field in selector_fields if field in row}
                    if selector_fields else spec.target_selector)
        if selector_fields and len(selector) != len(selector_fields):
            raise ValueError("FUSION_SELECTOR_FIELD_MISSING")
        if n > 1 and not selector:
            raise ValueError("FUSION_TARGET_SELECTORS_REQUIRED")
        selectors[key] = deepcopy(selector)
        facts = {f["canonical_field"]: f for f in parent.gold_lineage}
        if not set(fields) <= set(facts):
            raise ValueError("FUSION_PARENT_FIELDS_MISSING")
        for field in fields:
            lineage.append({**deepcopy(facts[field]), "surface_field": aliases[field]})
    if n == 1 and not any(k in config for k in ("selected_fields", "serializer", "selector_fields")):
        pair = deepcopy(first)
    else:
        spec = TaskSpecification("single_target" if n == 1 else "multi_target", list(targets),
                                 next(iter(selectors.values())) if n == 1 else {}, fields, "target",
                                 {"serializer": serializer, "schema": schema},
                                 target_selectors=selectors if n > 1 else {})
        selection = full_selection(spec)
        if n > 1:
            selection.validate_targets(targets, [r for r in source_table if r not in targets.values()])
        rows = [{aliases[field]: row[field] for field in fields} for row in targets.values()]
        identity = json.dumps([list(targets), fields, serializer, [p.task_view_id for p in parents]], sort_keys=True)
        task_id = "fusion_task_" + hashlib.sha256(identity.encode()).hexdigest()[:24]
        format_text = {"markdown_table": "a Markdown table", "columns_rows_json": "JSON with columns and rows",
                       "direct_json_object": "a JSON object"}[serializer]
        stem = "Extract " + ", ".join(schema) + " as " + format_text + "."
        if first.instruction_language == "zh":
            stem = "提取 " + ", ".join(schema) + "，输出格式为 " + format_text + "。"
        instruction = scope_instruction(stem, selection, first.instruction_language)
        pair = TaskPair(task_id, task_id, first.source_id, first.domain, first.language,
                        first.instruction_language, " ".join(p.canonical_text for p in parents),
                        "fixed_header", fields, schema, instruction, serializer,
                        default_registry.serialize(serializer, schema, rows), lineage,
                        audit_metadata={"task_spec": spec.to_dict(), "selection_spec": selection.to_dict(),
                                        "parent_base_ids": [p.task_view_id for p in parents]})
    context = build_context(pair, source_table, targets, scenario="row_competition" if m else "no_competition",
                            count=m, random_seed=random_seed)
    if m and not context.context_records:
        raise ValueError(context.source_lineage.get("competition_disabled_reason") or "FUSION_CONTEXT_UNAVAILABLE")
    return pair, context
