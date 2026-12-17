"""Instruction-visible selection constraints; never a replacement for identity."""
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class SelectionConstraint:
    field: str
    value: Any


@dataclass(frozen=True)
class TargetSelector:
    """One conjunctive identity clause, explicitly bound to a source record."""
    record_key: str
    constraints: tuple[SelectionConstraint, ...]

    def __post_init__(self):
        names = [c.field for c in self.constraints]
        if not self.record_key or not names or len(set(names)) != len(names):
            raise ValueError("SELECTION_TARGET_SELECTOR_INVALID")
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError("SELECTION_FIELDS_INVALID")

    def matches(self, record):
        return all(c.field in record and record[c.field] == c.value for c in self.constraints)


@dataclass(frozen=True)
class SelectionSpec:
    constraints: tuple[SelectionConstraint, ...]
    policy: str = "full_selector"
    metadata: dict[str, Any] = field(default_factory=dict)
    all_records: bool = False
    target_selectors: tuple[TargetSelector, ...] = ()

    def __post_init__(self):
        names = [item.field for item in self.constraints]
        if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
            raise ValueError("SELECTION_FIELDS_INVALID")
        if self.policy not in {"full_selector", "reduced_selector"}:
            raise ValueError("SELECTION_POLICY_INVALID")
        if self.all_records and self.constraints:
            raise ValueError("SELECTION_SCOPE_CONFLICT")
        if self.target_selectors:
            if self.constraints or self.all_records:
                raise ValueError("SELECTION_SCOPE_CONFLICT")
            keys = [s.record_key for s in self.target_selectors]
            if len(set(keys)) != len(keys):
                raise ValueError("SELECTION_SELECTOR_COLLISION")

    def to_dict(self):
        value = asdict(self)
        if not self.target_selectors:
            value.pop("target_selectors")
        return value

    @classmethod
    def from_dict(cls, value):
        return cls(tuple(SelectionConstraint(**c) for c in value["constraints"]),
                   value["policy"], value.get("metadata", {}), value.get("all_records", False),
                   tuple(TargetSelector(s["record_key"], tuple(SelectionConstraint(**c) for c in s["constraints"]))
                         for s in value.get("target_selectors", ())))

    @property
    def all_constraints(self):
        return self.constraints + tuple(c for s in self.target_selectors for c in s.constraints)

    def validate_targets(self, targets, contexts=()):
        if set(targets) != {s.record_key for s in self.target_selectors}:
            raise ValueError("SELECTION_TARGET_SET_CONFLICT")
        rows = list(targets.items()) + [(None, row) for row in contexts]
        for selector in self.target_selectors:
            matches = [key for key, row in rows if selector.matches(row)]
            if matches != [selector.record_key]:
                raise ValueError("SELECTION_SELECTOR_COLLISION")


def full_selection(spec):
    """Legacy API adapter. Renderers consume only the returned projection."""
    multi = spec.task_type == "multi_target"
    if spec.target_selectors:
        return SelectionSpec((), target_selectors=tuple(
            TargetSelector(key, tuple(SelectionConstraint(k, v) for k, v in spec.target_selectors[key].items()))
            for key in spec.target_records))
    return SelectionSpec(tuple(SelectionConstraint(k, v) for k, v in
                               spec.target_selector.items()) if not multi else (),
                         all_records=multi)
