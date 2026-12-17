"""Training-safe renderings for schema-expansion TaskPairs.

This module deliberately leaves the source adapters and legacy candidate pools
unchanged.  It removes source-internal identifiers from the trainable view
while retaining them in ``audit_metadata.internal_annotation``.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any


def _relation_answer(value: dict[str, Any]) -> dict[str, str]:
    return {
        "head": value["head"]["surface"],
        "relation": value["relation"]["relation_name"],
        "tail": value["tail"]["surface"],
    }


def _event_answer(value: dict[str, Any]) -> dict[str, str]:
    return {"event_type": value["event_type"]["name"], "trigger": value["trigger"]["text"]}


def _stable_choices(correct: str, distractor: str, source_id: str, task_kind: str) -> list[str]:
    """Return two distinct candidates in a reproducible, non-position-leaking order."""

    if not isinstance(correct, str) or not correct or not isinstance(distractor, str) or not distractor:
        raise ValueError("EXPANSION_V3_CANDIDATE_EMPTY")
    if correct == distractor:
        raise ValueError("EXPANSION_V3_CANDIDATES_NOT_DISTINCT")
    bit = hashlib.sha256(f"{source_id}:{task_kind}".encode("utf-8")).digest()[0] & 1
    return [correct, distractor] if bit == 0 else [distractor, correct]


def _relation_choices(answer: dict[str, Any], metadata: dict[str, Any], source_id: str, task_kind: str) -> list[str]:
    candidate = metadata["fewrel_provenance"].get("candidate_relation", {})
    return _stable_choices(answer["relation"]["relation_name"], candidate.get("relation_name", ""), source_id, task_kind)


def _event_choices(answer: dict[str, Any], metadata: dict[str, Any], source_id: str, task_kind: str) -> list[str]:
    candidate = metadata["maven_provenance"].get("candidate_event_type", {})
    return _stable_choices(answer["event_type"]["name"], candidate.get("event_type", ""), source_id, task_kind)


def rewrite_training_view(row: dict[str, Any]) -> tuple[dict[str, Any], list[str], list[str]]:
    """Return a V3 TaskPair view, its retained abilities, and review notes.

    This is intentionally deterministic and does not relabel source facts.  A
    source annotation can prove a dataset label, but textual semantic
    entailment of relation/event labels still needs a dedicated human or model
    review before a formal dataset export.
    """

    new = copy.deepcopy(row)
    metadata = new["audit_metadata"]
    schema = metadata["schema_type"]
    kind = metadata["task_kind"]
    changes: list[str] = []
    review = ["semantic_label_support_requires_review_before_formal_export"]

    if schema == "entity_relation":
        original = copy.deepcopy(new["gold_answer"])
        answers = original if isinstance(original, list) else [original]
        new["gold_answer"] = [_relation_answer(item) for item in answers]
        if not isinstance(original, list):
            new["gold_answer"] = new["gold_answer"][0]
        new["gold_lineage"] = [
            {**item, "source_value": (
                item["source_value"].get("surface") if item["canonical_field"] != "relation"
                else item["source_value"].get("relation_name")
            )}
            for item in new["gold_lineage"]
        ]
        metadata["internal_annotation"] = {"fewrel_gold": original}
        changes.append("moved_entity_ids_relation_ids_and_token_spans_to_metadata")
        if kind == "A":
            answer = answers[0]
            choices = _relation_choices(answer, metadata, new["source_id"], kind)
            new["canonical_text"] = (
                f"Marked head: {answer['head']['surface']}\nMarked tail: {answer['tail']['surface']}\n"
                f"Evidence: {row['canonical_text']}"
            )
            new["instruction"] = (
                "For the marked head and marked tail, choose the directed relation expressed "
                "in the evidence from: " + json.dumps(choices, ensure_ascii=False)
            )
            changes.append("made_A_head_and_tail_visible_without_disclosing_correct_relation")
        elif kind == "competition":
            answer = answers[0]
            choices = _relation_choices(answer, metadata, new["source_id"], kind)
            new["instruction"] = (
                "Using only Target evidence, extract its directed head-relation-tail fact. "
                "Relation candidates: " + json.dumps(choices, ensure_ascii=False)
            )
            changes.append("removed_internal_relation_ids_from_competition_candidates")
        abilities = ["directed_head_relation_tail", "entity_binding", kind]

    elif schema == "event":
        original = copy.deepcopy(new["gold_answer"])
        answers = original if isinstance(original, list) else [original]
        new["gold_answer"] = [_event_answer(item) for item in answers]
        if not isinstance(original, list):
            new["gold_answer"] = new["gold_answer"][0]
        new["gold_lineage"] = [
            item for item in new["gold_lineage"] if item["canonical_field"] != "arguments"
        ]
        for item in new["gold_lineage"]:
            item["source_value"] = (
                item["source_value"]["text"] if item["canonical_field"] == "trigger"
                else item["source_value"]["name"]
            )
        metadata["internal_annotation"] = {"maven_gold": original}
        changes.append("moved_event_ids_type_ids_sentence_indices_and_token_spans_to_metadata")
        changes.append("removed_unrequested_empty_arguments_container")
        new["selected_canonical_fields"] = ["event_type", "trigger"]
        new["surface_schema"] = {"event_type": "event_type", "trigger": "trigger"}
        if kind == "A":
            answer = answers[0]
            choices = _event_choices(answer, metadata, new["source_id"], kind)
            new["instruction"] = (
                f"For trigger {answer['trigger']['text']!r}, choose the event type expressed in "
                "the evidence from: " + json.dumps(choices, ensure_ascii=False)
            )
        abilities = ["event_type_trigger_binding", kind]

    elif schema == "multi_row_transaction":
        products = new["gold_answer"]["products"]
        for position, product in enumerate(products, 1):
            product.pop("source_line_number", None)
            product["product_index"] = position
        for position, item in enumerate(new["gold_lineage"], 1):
            value = item["source_value"]
            value.pop("source_line_number", None)
            value["product_index"] = position
            item.pop("source_line_number", None)
        changes.append("replaced_hidden_source_line_number_with_visible_product_index")
        abilities = ["invoice_multirow", "all_product_rows", "product_field_binding", "source_order"]
        review = []
    else:
        raise ValueError(f"EXPANSION_V3_UNKNOWN_SCHEMA:{schema}")

    metadata["training_view_version"] = "expansion_v3_preview"
    return new, changes, review


__all__ = ["rewrite_training_view"]
