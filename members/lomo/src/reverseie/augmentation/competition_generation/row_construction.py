"""Row-backed construction shared by generation and post-generation injection."""
import json
import re
from copy import deepcopy
from typing import Any, Callable

from .patterns import CompetitionSchema, get_pattern, resolve_pattern

COMPETITION_STRATEGIES = ("row_concat", "template_fusion", "llm_fusion")


def sample_parent_rows(parent: dict[str, Any]) -> dict[str, Any]:
    strategy = parent.get("competition_strategy", "row_concat")
    if strategy not in COMPETITION_STRATEGIES:
        raise ValueError("COMPETITION_STRATEGY_UNSUPPORTED")
    metadata = deepcopy(parent.get("metadata") or {})
    metadata.pop("skip_reason", None)
    metadata["competition_strategy"] = strategy
    competition_pattern = resolve_pattern(parent.get("competition_pattern"), parent.get("competition_type"))
    level = parent.get("difficulty_level", 2)
    metadata.update(competition_pattern=competition_pattern, competition_type=competition_pattern,
                    context_purpose="input_difficulty", difficulty_level=level)
    engine = get_pattern(competition_pattern, difficulty_level=level, seed=parent.get("sampling_seed", 0))
    source = parent.get("source_table")
    target = parent.get("target_row")
    schema = parent.get("selected_schema")
    fields = parent.get("target_fields") or [parent.get("target")]
    entities = parent.get("entity_fields")
    if not isinstance(source, list) or not isinstance(target, dict) or not schema or not entities:
        return {**metadata, "skip_reason": "REAL_SOURCE_ROWS_AND_ENTITY_FIELDS_REQUIRED"}
    if parent.get("target") not in fields:
        return {**metadata, "skip_reason": "TARGET_FIELD_NOT_SELECTED"}
    if str(target.get(parent["target"])) != str((parent.get("gold") or {}).get("value", "")):
        return {**metadata, "skip_reason": "TARGET_ROW_GOLD_MISMATCH"}
    options = parent.get("schema_options") or {}
    if not isinstance(options, dict):
        raise ValueError("schema_options must be a mapping")
    spec = CompetitionSchema(fields=tuple(schema), target_fields=tuple(fields),
                             entity_fields=tuple(entities), **options)
    scope = parent.get("scope_fields") or list(entities)
    if competition_pattern == "temporal" and not parent.get("scope_fields"):
        scope = list(dict.fromkeys([*entities, *spec.temporal_fields]))
    if not isinstance(scope, (list, tuple)) or not set(scope) <= set(schema):
        raise ValueError("scope_fields must belong to selected schema")
    instruction = str(parent.get("instruction", ""))
    if any(not str(target.get(key, "")).strip() or
           not re.search(r"(?<!\w)" + re.escape(str(target[key])) + r"(?!\w)", instruction)
           for key in scope):
        return {**metadata, "skip_reason": "INSTRUCTION_NOT_TARGET_ENTITY_SCOPED"}
    # Generate the full eligible pool before the legacy scalar projection/cap.
    engine = get_pattern(competition_pattern, count=len(source),
                          difficulty_level=level, seed=parent.get("sampling_seed", 0))
    sample = engine.generate_context(target, source, spec)
    limit = parent.get("distractor_count", 2)
    if type(limit) is not int or limit < 0:
        raise ValueError("distractor_count must be a nonnegative integer")
    accepted, used = [], {str(target[parent["target"]])}
    excluded = 0
    for row in sample.context_records:
        value = str(row[parent["target"]])
        if value in used:
            excluded += 1
            continue
        if len(accepted) < limit:
            accepted.append(row)
            used.add(value)
    reason = sample.skip_reason
    if not accepted and excluded:
        reason = "NO_DISTINCT_SCALAR_PROBE_CANDIDATE"
    # Same-entity tuple/time/relation rows require an explicit unique scope.
    if any(all(row[k] == target[k] for k in scope) for row in accepted):
        accepted = []
        reason = "TARGET_SCOPE_NOT_UNIQUE"
    final = engine.make_context(target, accepted, source, spec, reason)
    metadata.update(final.metadata)
    metadata["competition_context"] = final.to_dict()
    metadata.update(
        competition_candidates=[final.target_record, *final.context_records],
        selected_schema=list(schema), target_fields=list(fields), entity_fields=list(entities),
        scope_fields=list(scope), scalar_projection_excluded=excluded,
        sampling_strategy="natural_row_distractor" if competition_pattern == "row" else "natural_structured_candidate",
    )
    if final.skip_reason:
        metadata["skip_reason"] = final.skip_reason
    return metadata


def row_text(row: dict[str, Any], schema: list[str]) -> str:
    # JSON string encoding avoids ambiguous delimiters inside cell values.
    return "Record: " + "; ".join(
        f"{key} = {json.dumps(row[key], ensure_ascii=False)}" for key in schema
    ) + "."


def render_row_blocks(blocks: list[str], strategy: str,
                      rewrite_fn: Callable[[str, str], Any] | None = None) -> str:
    if strategy == "row_concat":
        return "\n".join(blocks)
    if strategy == "template_fusion":
        return " Alongside it, ".join(blocks)
    if strategy != "llm_fusion":
        raise ValueError("COMPETITION_STRATEGY_UNSUPPORTED")
    if rewrite_fn is None:
        raise ValueError("LLM_FUSION_REQUIRES_REWRITE_FN")
    # The LLM arranges complete records, not independent entity/value slots.
    # Restrict this first interface to ordering so bindings cannot be rewritten.
    system = "Arrange record blocks for a passage. Return JSON only with order, a permutation of the supplied integer indices. Never add or remove a record."
    raw = rewrite_fn(system, json.dumps({"records": blocks}, ensure_ascii=False))
    content = raw.content if hasattr(raw, "content") else raw
    try:
        data = json.loads(content)
        order = data["order"]
        if set(data) != {"order"} or not isinstance(order, list) or any(type(i) is not int for i in order) or sorted(order) != list(range(len(blocks))):
            raise ValueError
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("INVALID_LLM_ROW_ORDER") from exc
    return " Alongside it, ".join(blocks[i] for i in order)
