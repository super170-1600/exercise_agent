"""Canonical fusion-scenario adapter for the retained natural row selectors."""
from copy import deepcopy
import hashlib
import json
import re
import random

from reverseie.augmentation.competition_generation.patterns import CompetitionSchema, get_pattern
from reverseie.augmentation.competition_generation.context_selection import select_context_pair
from ...base import FusionContext


SCENARIOS = ("no_competition", "value_competition", "entity_competition",
             "attribute_binding_competition", "row_competition", "tuple_competition",
             "schema_competition", "temporal_competition", "relation_competition")


def build_context(pair, source_table, target_records, *, selected_fields=None,
                  scenario="no_competition", entity_fields=(), scope_fields=(),
                  schema_options=None, count=2, competition_profile="random",
                  random_seed=0, overlap_excluded_fields=(),
                  overlap_preferred_fields=()):
    """target_records maps original gold_lineage.record_key to actual source rows.

    Context selection is independent of rendering method. All experiment arms
    should reuse the same returned context. No difficulty level is exposed.
    """
    if scenario not in SCENARIOS:
        raise ValueError("FUSION_SCENARIO_UNSUPPORTED")
    if not isinstance(target_records, dict) or not target_records:
        raise ValueError("FUSION_TARGET_RECORDS_REQUIRED")
    if any(row not in source_table for row in target_records.values()):
        raise ValueError("FUSION_TARGET_NOT_IN_SOURCE")
    if len(target_records) > 1:
        if "task_spec" not in pair.audit_metadata and len({f["record_key"] for f in pair.gold_lineage}) == 1:
            raise ValueError("FUSION_TARGET_RECORD_SET_CHANGED")
        return _build_multi_context(pair, source_table, target_records,
                                    selected_fields, scenario, count, random_seed)
    task_spec = None
    selection = None
    disabled_reason = None
    if "task_spec" in pair.audit_metadata:
        from reverseie.task import TaskSpecification, InstructionValidator
        task_spec = TaskSpecification.from_pair(pair)
        from reverseie.core.contracts.selection import SelectionSpec, full_selection
        selection = (SelectionSpec.from_dict(pair.audit_metadata["selection_spec"])
                     if "selection_spec" in pair.audit_metadata else full_selection(task_spec))
        task_spec.validate_pair(pair, target_records)
        if scenario != "no_competition":
            if not task_spec.competition_enabled:
                scenario, disabled_reason = "no_competition", "TASK_SELECTOR_MISSING"
            elif InstructionValidator().validate(pair.instruction, selection):
                raise ValueError("FUSION_INSTRUCTION_NOT_TARGET_SCOPED")
            else:
                if sum(all(row.get(k) == v for k,v in task_spec.target_selector.items()) for row in source_table) != 1:
                    raise ValueError("FUSION_TARGET_SCOPE_NOT_UNIQUE")
                scope_fields = tuple(task_spec.target_selector)
                entity_fields = tuple(entity_fields or scope_fields)
    fields = tuple(selected_fields or dict.fromkeys([*pair.selected_canonical_fields, *entity_fields, *(task_spec.target_selector if task_spec and task_spec.competition_enabled else ())]))
    provisional = FusionContext(deepcopy(target_records), [], fields, scenario, {})
    provisional.validate_pair(pair)
    others = []
    competition_metadata = None
    if scenario != "no_competition":
        if len(target_records) != 1:
            raise ValueError("COMPETITION_SCENARIO_REQUIRES_SINGLE_TARGET")
        target = next(iter(target_records.values()))
        # Selector ranking fields are not supervision fields: an entity can
        # legitimately be part of Gold while remaining the row identity.
        ranking_fields = tuple(f for f in pair.selected_canonical_fields if f not in entity_fields)
        if not ranking_fields:
            ranking_fields = tuple(f for f in fields if f not in entity_fields)
        spec = CompetitionSchema(fields, ranking_fields, tuple(entity_fields),
                                 **(schema_options or {}))
        scope = tuple(scope_fields or entity_fields)
        if not scope or not set(scope) <= set(fields) or any(
            not re.search(r"(?<!\w)" + re.escape(str(target[k])) + r"(?!\w)", pair.instruction) for k in (tuple(c.field for c in selection.constraints) if selection else scope)
        ):
            raise ValueError("FUSION_INSTRUCTION_NOT_TARGET_SCOPED")
        pattern = get_pattern(scenario.removesuffix("_competition"), count=count,
                              seed=random_seed)
        result = pattern.generate_context(target, source_table, spec)
        if result.status != "ready":
            raise ValueError("FUSION_CONTEXT_UNAVAILABLE:" + str(result.skip_reason))
        if competition_profile == "random":
            others = result.context_records
            # Compatibility means preserving the current pattern selection exactly.
            profiled = select_context_pair(
                target, others, source_table,
                tuple(task_spec.target_selector) if task_spec else scope,
                count=len(others),
                requested_profile="random", random_seed=random_seed,
                stable_id=pair.task_view_id, overlap_fields=tuple(fields),
                excluded_fields=tuple(overlap_excluded_fields))
        else:
            candidates = []
            seen = []
            candidate_pool = (source_table if pattern.competition_pattern == "row"
                              else pattern.pool(target, source_table, spec))
            for candidate in candidate_pool:
                if candidate == target or candidate in seen:
                    continue
                seen.append(candidate)
                if any(k not in candidate or candidate[k] is None for k in spec.fields):
                    continue
                if any(type(candidate[k]) is not type(target[k]) for k in spec.fields):
                    continue
                # C3 row competition admits any complete, type-compatible real row.
                # Specialized scenario semantics retain their pattern eligibility.
                if pattern.competition_pattern == "row" or pattern.eligible(target, candidate, spec):
                    candidates.append(candidate)
            preferred = tuple(dict.fromkeys([*overlap_preferred_fields, *fields]))
            profiled = select_context_pair(
                target, candidates, source_table,
                tuple(task_spec.target_selector) if task_spec else scope,
                count=count,
                requested_profile=competition_profile, random_seed=random_seed,
                stable_id=pair.task_view_id, overlap_fields=preferred,
                excluded_fields=tuple(overlap_excluded_fields))
            others = profiled.context_records
        competition_metadata = {**result.metadata, **profiled.metadata,
                                "selection_random_seed": random_seed}
        if any(all(row[k] == target[k] for k in scope) for row in others):
            raise ValueError("FUSION_TARGET_SCOPE_NOT_UNIQUE")
        if task_spec:
            from reverseie.pairing.selectors import SelectorPolicy
            recomputed = SelectorPolicy("reduced_selector").select(task_spec, target, others)
            competition_metadata["selection_spec"] = recomputed.to_dict()
    rows = [*target_records.values(), *others]
    lineage = {
        "source_id": pair.source_id,
        "competition_disabled_reason": disabled_reason,
        "task_spec": task_spec.to_dict() if task_spec else None,
        "source_table_sha256": hashlib.sha256(json.dumps(source_table, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        "source_row_indices": [source_table.index(row) for row in rows],
        "base_gold_lineage": deepcopy(pair.gold_lineage),
        "competition": deepcopy(competition_metadata),
    }
    context = FusionContext(deepcopy(target_records), deepcopy(others), fields, scenario, lineage)
    return context


def _build_multi_context(pair, source_table, targets, selected_fields, scenario, count, seed):
    """Row competition for an explicit target set; specialized patterns stay single-target."""
    from reverseie.task import TaskSpecification, InstructionValidator
    from reverseie.core.contracts.selection import full_selection
    if scenario not in {"row_competition", "no_competition"}:
        raise ValueError("FUSION_MULTI_TARGET_SCENARIO_UNSUPPORTED")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("FUSION_COMPETITION_COUNT_INVALID")
    # Coverage/binding errors are reported before task-spec cardinality errors.
    from reverseie.supervision.target_validation import validate_target_supervision
    validate_target_supervision(pair, targets, [])
    spec = TaskSpecification.from_pair(pair)
    spec.validate_pair(pair, targets)
    selection = full_selection(spec)
    others = [row for row in source_table if row not in targets.values()]
    if selection.target_selectors:
        selection.validate_targets(targets, others)
    elif scenario != "no_competition" and count:
        raise ValueError("SELECTION_ALL_RECORDS_WITH_DISTRACTORS")
    if InstructionValidator().validate(pair.instruction, selection):
        raise ValueError("FUSION_INSTRUCTION_NOT_TARGET_SCOPED")
    fields = tuple(dict.fromkeys([*(selected_fields or pair.selected_canonical_fields),
                                 *(c.field for c in selection.all_constraints)]))
    if any(field not in row for row in targets.values() for field in fields):
        raise ValueError("FUSION_SELECTED_FIELD_MISSING")
    pool = [row for row in others if all(field in row and row[field] is not None for field in fields)]
    count = count if scenario != "no_competition" else 0
    if len(pool) < count:
        raise ValueError("FUSION_CONTEXT_UNAVAILABLE:insufficient_candidates")
    contexts = random.Random(seed).sample(pool, count)
    lineage = {
        "source_id": pair.source_id, "task_spec": spec.to_dict(),
        "competition_disabled_reason": None,
        "source_table_sha256": hashlib.sha256(json.dumps(source_table, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        "source_row_indices": [source_table.index(row) for row in [*targets.values(), *contexts]],
        "base_gold_lineage": deepcopy(pair.gold_lineage),
    }
    context = FusionContext(deepcopy(targets), deepcopy(contexts), fields, scenario, lineage)
    context.validate_pair(pair)
    return context
