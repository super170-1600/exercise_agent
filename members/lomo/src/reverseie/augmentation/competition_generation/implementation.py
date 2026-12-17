"""Controlled Competition Generation V0.

Planning owns candidate values and semantics. Rendering only realizes registered
placeholder facts, and probing remains an independent measurement stage.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from .row_construction import sample_parent_rows, row_text, render_row_blocks
from reverseie.augmentation.operators.candidate_generator import extract_numeric_literals
from reverseie.augmentation.operators.placeholders import restore_placeholders, validate_placeholders


OPERATOR_REGISTRY = {
    "state_revision": {
        "target_terms": ("current", "final", "approved", "effective", "latest"),
        "roles": (
            ("previous", "same_entity_previous_state"),
            ("provisional", "same_entity_provisional_state"),
        ),
    },
    "temporal_stage": {
        "target_terms": ("issue_date", "approval_date", "effective_date"),
        "roles": (
            ("application_date", "earlier_process_stage"),
            ("review_date", "immediately_prior_stage"),
            ("expiry_date", "later_related_stage"),
        ),
    },
    "measurement_revision": {
        "target_terms": ("corrected_value", "official_value", "final_measurement", "reported_value"),
        "roles": (
            ("preliminary", "same_measurement_preliminary_state"),
            ("estimate", "same_measurement_estimated_state"),
        ),
    },
}


@dataclass(frozen=True)
class CompetitionCandidate:
    value: str
    role: str
    semantic_role: str
    relation_to_target: str
    provenance: str
    value_type: str
    source_field: str | None = None
    generation_rule: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CompetitionPlan:
    sample_id: str
    target: str
    instruction: str
    gold: CompetitionCandidate
    competitors: list[CompetitionCandidate]
    operator: str | None
    value_type: str
    plan_status: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CompetitionRenderedPair:
    control_text_placeholder: str
    competition_text_placeholder: str
    control_text: str
    competition_text: str
    placeholder_map: dict[str, dict[str, Any]]
    gate: dict[str, Any]
    rewrite_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CompetitionProbeComparison:
    delta_H: float
    delta_PG: float
    delta_margin: float
    control_misleading: bool
    competition_misleading: bool
    entropy_increased: bool
    margin_decreased: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_operator(target: str, metadata: dict[str, Any] | None = None) -> str | None:
    metadata = metadata or {}
    requested = metadata.get("operator")
    if requested:
        if requested not in OPERATOR_REGISTRY:
            return None
        return requested if operator_compatible(requested, target, metadata) else None
    normalized = target.casefold()
    for name, spec in OPERATOR_REGISTRY.items():
        if any(term in normalized for term in spec["target_terms"]):
            return name
    return None


def operator_compatible(operator: str, target: str, metadata: dict[str, Any] | None = None) -> bool:
    if operator not in OPERATOR_REGISTRY:
        return False
    normalized = target.casefold()
    return any(term in normalized for term in OPERATOR_REGISTRY[operator]["target_terms"])


def build_competition_plan(parent: dict[str, Any]) -> CompetitionPlan:
    target = str(parent.get("target", ""))
    metadata = dict(parent.get("metadata") or {})
    if parent.get("operator"):
        metadata["operator"] = parent["operator"]
    operator = select_operator(target, metadata)
    gold_data = parent.get("gold") or {}
    value_type = str(parent.get("value_type") or gold_data.get("value_type") or "")
    gold = CompetitionCandidate(
        str(gold_data.get("value", "")), "gold",
        str(gold_data.get("semantic_role") or target), "target_value",
        str(gold_data.get("provenance") or "existing"), value_type,
        source_field=gold_data.get("source_field") or target,
    )
    metadata = sample_parent_rows(parent)
    rows = metadata.get("competition_candidates", [])
    competitors = [
        CompetitionCandidate(str(row[target]), "competitor", target,
            ("different_entity_same_attribute" if metadata["competition_pattern"] == "row" else metadata["competition_pattern"] + "_competition"), "source_table", value_type,
            source_field=target, generation_rule=metadata["sampling_strategy"])
        for row in rows[1:]
    ]
    status = "ready" if competitors and not metadata.get("skip_reason") else "unsupported"
    return CompetitionPlan(str(parent.get("sample_id", "")), target, str(parent.get("instruction", "")),
                           gold, competitors, "natural_row_distractor", value_type, status, metadata)


def build_placeholder_map(plan: CompetitionPlan) -> dict[str, dict[str, Any]]:
    candidates = [plan.gold, *plan.competitors]
    mapping = {}
    for index, candidate in enumerate(candidates):
        placeholder = "[[GOLD_0]]" if candidate.role == "gold" else f"[[COMP_{index - 1}]]"
        mapping[placeholder] = {
            "record_index": index,
            "field": candidate.semantic_role,
            "value": row_text(plan.metadata["competition_candidates"][index], plan.metadata["selected_schema"]),
            "surface_lineage": {
                "canonical_field": candidate.semantic_role,
                "selected_surface": candidate.semantic_role.replace("_", " "),
                "surface_source": "competition_plan",
                "placeholder": placeholder,
            },
        }
    return mapping


def build_render_prompt(plan: CompetitionPlan, placeholder_map: dict[str, dict[str, Any]]) -> tuple[str, str]:
    facts = [
        {"placeholder": key, "semantic_role": value["field"], "role": "gold" if key.startswith("[[GOLD") else "competitor"}
        for key, value in placeholder_map.items()
    ]
    system = """Render registered placeholder facts into a controlled text pair. You may realize facts, but never invent or alter them. Return JSON only.
Rules:
1. Preserve every placeholder exactly once in EACH text.
2. Do not create new numeric, date, money, or entity values.
3. Do not alter or split placeholders.
4. Preserve all semantic facts.
5. Gold must remain the unique correct value for the target.
6. Control must express every role-to-value binding explicitly.
7. Each placeholder represents a COMPLETE entity-attribute-value record. Preserve its identity and do not claim temporal or same-entity relations between records.
8. Do not explain the task.
Return exactly: {"control_text":"...","competition_text":"..."}."""
    user = json.dumps({"target": plan.target, "instruction": plan.instruction, "operator": plan.operator, "render_modes": ["control", "competition"], "placeholder_facts": facts}, ensure_ascii=False)
    return system, user


def deterministic_render(plan: CompetitionPlan, placeholder_map: dict[str, dict[str, Any]]) -> dict[str, str]:
    blocks = list(placeholder_map)
    return {"control_text": render_row_blocks(blocks, "row_concat"),
            "competition_text": render_row_blocks(blocks, plan.metadata["competition_strategy"])}


def extra_value_gate(text: str, placeholder_map: dict[str, dict[str, Any]], value_type: str) -> dict[str, Any]:
    stripped = text
    for placeholder in placeholder_map:
        stripped = stripped.replace(placeholder, "")
    introduced = sorted(extract_numeric_literals(stripped)) if value_type in {"money", "number", "date"} else []
    return {"passed": not introduced, "introduced_values": introduced, "reject_reasons": ["INTRODUCED_SAME_TYPE_VALUE"] if introduced else []}


def _restored_fact_gate(text: str, plan: CompetitionPlan) -> dict[str, Any]:
    candidates = [plan.gold, *plan.competitors]
    counts = {
        candidate.value: len(re.findall(rf"(?<!\w){re.escape(candidate.value)}(?!\w)", text))
        for candidate in candidates
    }
    distinct = len(counts) == len(candidates)
    roles = [candidate.role for candidate in candidates]
    passed = distinct and roles.count("gold") == 1 and all(count == 1 for count in counts.values())
    return {"passed": passed, "value_counts": counts, "candidate_values_distinct": distinct, "gold_role_count": roles.count("gold"), "metadata_preserved": True, "reject_reasons": [] if passed else ["COMPETITION_FACT_GATE_FAILED"]}


def render_competition_pair(plan: CompetitionPlan, rewrite_fn: Callable[[str, str], Any] | None = None) -> CompetitionRenderedPair:
    if plan.plan_status != "ready":
        raise ValueError("COMPETITION_PLAN_NOT_READY")
    mapping = build_placeholder_map(plan)
    if plan.metadata["competition_strategy"] == "llm_fusion":
        rendered = {
            "control_text": render_row_blocks(list(mapping), "row_concat"),
            "competition_text": render_row_blocks(list(mapping), "llm_fusion", rewrite_fn),
        }
        rewrite_status = "llm"
    elif rewrite_fn is None:
        rendered = deterministic_render(plan, mapping)
        rewrite_status = "deterministic"
    else:
        system, user = build_render_prompt(plan, mapping)
        completion = rewrite_fn(system, user)
        content = completion.content if hasattr(completion, "content") else completion
        try:
            rendered = json.loads(content)
            if set(rendered) != {"control_text", "competition_text"} or not all(isinstance(rendered[key], str) and rendered[key].strip() for key in rendered):
                raise ValueError
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise RuntimeError("COMPETITION_RENDER_INVALID_JSON") from exc
        rewrite_status = "llm"
    gate: dict[str, Any] = {}
    restored = {}
    for mode in ("control", "competition"):
        placeholder_text = rendered[f"{mode}_text"]
        placeholder_gate = validate_placeholders(placeholder_text, mapping)
        value_gate = extra_value_gate(placeholder_text, mapping, plan.value_type)
        if not placeholder_gate["passed"] or not value_gate["passed"]:
            raise ValueError(f"{mode.upper()}_PRE_RESTORE_GATE_FAILED")
        restored_text, _spans = restore_placeholders(placeholder_text, mapping)
        fact_gate = _restored_fact_gate(restored_text, plan)
        if not fact_gate["passed"]:
            raise ValueError(f"{mode.upper()}_FACT_GATE_FAILED")
        gate[mode] = {"placeholder": placeholder_gate, "extra_value": value_gate, "fact": fact_gate}
        restored[mode] = restored_text
    return CompetitionRenderedPair(rendered["control_text"], rendered["competition_text"], restored["control"], restored["competition"], mapping, gate, rewrite_status)


def build_probe_request(plan: CompetitionPlan, pair: CompetitionRenderedPair) -> dict[str, Any]:
    candidates = [{"value": row.value, "role": row.role} for row in [plan.gold, *plan.competitors]]
    return {"samples": [
        {"sample_id": f"{plan.sample_id}-control", "source_text": pair.control_text, "instruction": plan.instruction, "target": plan.target, "candidates": candidates},
        {"sample_id": f"{plan.sample_id}-competition", "source_text": pair.competition_text, "instruction": plan.instruction, "target": plan.target, "candidates": [dict(row) for row in candidates]},
    ]}


def compare_competition_pair(control: dict[str, Any], competition: dict[str, Any]) -> CompetitionProbeComparison:
    for profile in (control, competition):
        if profile.get("status") != "complete":
            raise ValueError("PAIR_PROFILE_INCOMPLETE")
    delta_h = competition["H_cand"] - control["H_cand"]
    delta_pg = competition["P_G"] - control["P_G"]
    delta_margin = competition["M_G"] - control["M_G"]
    return CompetitionProbeComparison(delta_h, delta_pg, delta_margin, bool(control["misleading"]), bool(competition["misleading"]), delta_h > 0, delta_margin < 0)
