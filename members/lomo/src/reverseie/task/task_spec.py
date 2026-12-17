"""Semantic IE task constraints, independent of text and negative generation."""
from dataclasses import dataclass, asdict, field
from copy import deepcopy
import json

from reverseie.core.contracts import GoldLineageView


@dataclass(frozen=True)
class TaskSpecification:
    task_type: str
    target_records: list
    target_selector: dict
    target_fields: list[str]
    extraction_scope: str
    output_format: dict
    target_selectors: dict[str, dict] = field(default_factory=dict)

    def __post_init__(self):
        if self.task_type not in {"single_target", "multi_target"}:
            raise ValueError("TASK_SPEC_TYPE_INVALID")
        if not self.target_records or len(set(self.target_records)) != len(self.target_records):
            raise ValueError("TASK_SPEC_RECORDS_INVALID")
        single = self.task_type == "single_target"
        if not isinstance(self.target_selectors, dict) or any(
                not isinstance(clause, dict) for clause in self.target_selectors.values()):
            raise ValueError("TASK_SPEC_SELECTOR_TARGET_CONFLICT")
        if single != (len(self.target_records) == 1):
            raise ValueError("TASK_SPEC_CARDINALITY_CONFLICT")
        subset = not single and bool(self.target_selectors)
        if self.extraction_scope != ("target" if single or subset else "all_records"):
            raise ValueError("TASK_SPEC_SCOPE_CONFLICT")
        if subset:
            if self.target_selector or set(self.target_selectors) != set(self.target_records):
                raise ValueError("TASK_SPEC_SELECTOR_TARGET_CONFLICT")
            clauses = list(self.target_selectors.values())
            if any(clause in clauses[:i] for i, clause in enumerate(clauses)):
                raise ValueError("SELECTION_SELECTOR_COLLISION")
            from reverseie.core.contracts.selection import full_selection
            full_selection(self)  # Validate every conjunctive clause structurally.
        elif self.target_selectors:
            raise ValueError("TASK_SPEC_SELECTOR_TARGET_CONFLICT")
        if not single and not subset and self.target_selector != {"mode": "all_records"}:
            raise ValueError("TASK_SPEC_ALL_RECORDS_SELECTOR_REQUIRED")
        if not self.target_fields or len(set(self.target_fields)) != len(self.target_fields):
            raise ValueError("TASK_SPEC_FIELDS_INVALID")

    def to_dict(self):
        value = deepcopy(asdict(self))
        if not self.target_selectors:
            value.pop("target_selectors")
        return value

    @property
    def competition_enabled(self):
        return bool(self.target_selectors) or (self.task_type == "single_target" and bool(self.target_selector))

    def validate_pair(self, pair, records=None):
        lineage = GoldLineageView.from_sequence(pair.gold_lineage)
        if set(self.target_records) != {fact.record_key for fact in lineage}:
            raise ValueError("TASK_SPEC_GOLD_RECORD_CONFLICT")
        if self.target_fields != pair.selected_canonical_fields:
            raise ValueError("TASK_SPEC_GOLD_FIELDS_CONFLICT")
        if self.output_format != {"serializer": pair.serializer, "schema": pair.surface_schema}:
            raise ValueError("TASK_SPEC_FORMAT_CONFLICT")
        if records is not None:
            if set(records) != set(self.target_records):
                raise ValueError("TASK_SPEC_TARGET_RECORD_CONFLICT")
            for fact in lineage:
                if records[fact.record_key].get(fact.canonical_field) != fact.value:
                    raise ValueError("TASK_SPEC_GOLD_VALUE_CONFLICT")
            if self.task_type == "single_target" and any(
                records[self.target_records[0]].get(k) != v for k,v in self.target_selector.items()
            ):
                raise ValueError("TASK_SPEC_SELECTOR_TARGET_CONFLICT")
            if self.target_selectors:
                from reverseie.core.contracts.selection import full_selection
                full_selection(self).validate_targets(records)

    def resolve_target_records(self, source_records):
        """Resolve source identity explicitly; never infer a target from row position."""
        if self.target_selectors:
            from reverseie.core.contracts.selection import full_selection
            targets = {}
            for selector in full_selection(self).target_selectors:
                matches = [row for row in source_records if selector.matches(row)]
                if len(matches) != 1:
                    raise ValueError("SELECTION_SELECTOR_COLLISION")
                targets[selector.record_key] = matches[0]
            if len({id(row) for row in targets.values()}) != len(targets):
                raise ValueError("SELECTION_SELECTOR_COLLISION")
            return targets
        targets = {row["_record_key"]: row for row in source_records if row.get("_record_key") in self.target_records}
        if set(targets) != set(self.target_records):
            raise ValueError("SEMANTIC_FUSION_TARGET_IDENTITY_REQUIRED")
        return targets

    @classmethod
    def from_pair(cls, pair):
        if "task_spec" in pair.audit_metadata:
            spec = cls(**deepcopy(pair.audit_metadata["task_spec"]))
        else:
            ids = list(
                dict.fromkeys(
                    fact.record_key
                    for fact in GoldLineageView.from_sequence(
                        pair.gold_lineage
                    )
                )
            )
            single = len(ids) == 1
            spec = cls("single_target" if single else "multi_target", ids,
                       {} if single else {"mode":"all_records"}, list(pair.selected_canonical_fields),
                       "target" if single else "all_records",
                       {"serializer":pair.serializer,"schema":deepcopy(pair.surface_schema)})
        spec.validate_pair(pair)
        return spec


def create_spec(source, facts, fields, aliases, serializer, selector_fields=()):
    ids=list(dict.fromkeys(f.record_key for f in facts))
    single=len(ids)==1
    selector={}
    if single:
        # Only explicit configuration chooses identity fields; do not guess from Gold.
        row=next((r for r in source.records if r.get("_record_key")==ids[0]), None)
        if row and selector_fields and all(k in row and row[k] is not None for k in selector_fields):
            selector={k:row[k] for k in selector_fields}
            if sum(all(r.get(k)==v for k,v in selector.items()) for r in source.records)!=1:
                selector={}
    return TaskSpecification("single_target" if single else "multi_target", ids,
        selector if single else {"mode":"all_records"}, list(fields),
        "target" if single else "all_records",
        {"serializer":serializer,"schema":{aliases[k]:k for k in fields}})


def scope_instruction(instruction, spec, language):
    from reverseie.core.contracts.selection import SelectionSpec, full_selection
    spec = spec if isinstance(spec, SelectionSpec) else full_selection(spec)
    if spec.target_selectors:
        suffix = subset_scope_instruction(spec, language)
        return instruction if instruction.endswith(suffix) else instruction + " " + suffix
    if spec.all_records:
        suffix = "Extract all records in the passage."
    elif spec.constraints:
        selector = "; ".join(c.field + " = " + json.dumps(c.value,ensure_ascii=False) for c in spec.constraints)
        suffix = "Extract only the record where " + selector + "."
    else:
        return instruction
    if language == "zh":
        suffix = ("\u63d0\u53d6\u6587\u4e2d\u6240\u6709\u8bb0\u5f55\u3002" if spec.all_records else
                  "\u4ec5\u63d0\u53d6\u6ee1\u8db3 " + selector + " \u7684\u8bb0\u5f55\u3002")
    return instruction if instruction.endswith(suffix) else instruction + " " + suffix


def subset_scope_instruction(selection, language):
    """Render the formal disjunction; evidence identity never uses text position."""
    clauses = ["(" + " AND ".join(c.field + " = " + json.dumps(c.value, ensure_ascii=False)
                                   for c in selector.constraints) + ")"
               for selector in selection.target_selectors]
    expression = " OR ".join(clauses)
    if language == "zh":
        return "仅提取满足 " + expression + " 的记录。每条匹配记录输出一行。排除其他记录。行顺序不限。"
    return ("Extract only records matching " + expression +
            ". Return one row per matching record. Exclude all other records. Row order is unrestricted.")
