"""Deterministic selector policies over an explicit candidate universe."""
from dataclasses import replace

from reverseie.core.contracts.selection import SelectionSpec, full_selection


def validate_selection(selection, target, contexts):
    """Count rows, not distinct values: duplicate target rows are ambiguous."""
    rows = [target, *contexts]
    matches = [i for i, row in enumerate(rows) if all(
        c.field in row and row[c.field] == c.value for c in selection.constraints
    )]
    if selection.all_records or not selection.constraints or matches != [0]:
        raise ValueError("SELECTION_TARGET_NOT_UNIQUE:" + str(len(matches)))
    return 1


class SelectorPolicy:
    def __init__(self, policy="full_selector"):
        if policy not in {"full_selector", "reduced_selector"}:
            raise ValueError("SELECTION_POLICY_INVALID")
        self.policy = policy

    def select(self, task_spec, target, context_records=None):
        full = full_selection(task_spec)
        if full.target_selectors:
            full.validate_targets(target, context_records or ())
            return replace(full, metadata={"fallback_reason": "multi_target_full_selector"}) if self.policy == "reduced_selector" else full
        if full.all_records or not full.constraints:
            if self.policy == "reduced_selector":
                raise ValueError("SELECTION_SINGLE_TARGET_SELECTOR_REQUIRED")
            return full
        if any(c.field not in target or target[c.field] != c.value for c in full.constraints):
            raise ValueError("SELECTION_TARGET_IDENTITY_CONFLICT")
        if context_records is None:
            return replace(full, metadata={"fallback_reason": "candidate_set_unavailable"})
        contexts = list(context_records)
        validate_selection(full, target, contexts)
        if self.policy == "full_selector":
            return full
        # Stable deletion in configured order; no ranking or difficulty scoring.
        constraints = list(full.constraints)
        ambiguous = 0
        for constraint in full.constraints:
            if len(constraints) == 1:
                break
            trial = SelectionSpec(tuple(c for c in constraints if c != constraint), self.policy)
            try:
                validate_selection(trial, target, contexts)
            except ValueError:
                ambiguous += 1
            else:
                constraints = list(trial.constraints)
        reduced = len(constraints) < len(full.constraints)
        return SelectionSpec(tuple(constraints), self.policy if reduced else "full_selector",
                             {"fallback_reason": None if reduced else "no_unique_reduction",
                              "ambiguous_candidate_count": ambiguous})
