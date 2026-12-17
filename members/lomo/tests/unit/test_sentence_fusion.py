from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from reverseie.application import PostFusionWorkflow
from reverseie.augmentation.fusion import LLMFusion, StructuredCodeFusion, build_context
from reverseie.core import TaskPair
from reverseie.core.contracts import SentenceFusionInput, SentenceFusionResult
from reverseie.quality.naturalness_judge import BOOLS, LISTS, SCORES
from reverseie.supervision import NegativeBuilder


def _fixture():
    rows = [{"name": "Alice", "age": 31, "city": "Paris"},
            {"name": "Bob", "age": 32, "city": "Lyon"}]
    pair = TaskPair(
        task_view_id="pair1", group_id="group1", source_id="source1", domain="people",
        language="en", instruction_language="en",
        canonical_text="Alice is 31 years old and lives in Paris.",
        header_type="fixed_header", selected_canonical_fields=["age"],
        surface_schema={"age": "age"}, instruction="Extract age for Alice as JSON.",
        serializer="direct_json_object", gold_answer={"age": 31},
        gold_lineage=[{"record_key": "r1", "canonical_field": "age",
                       "surface_field": "age", "value": 31, "evidence": "31"}],
        pair_gate_status="ACCEPTED")
    context = build_context(pair, rows, {"r1": rows[0]},
                            selected_fields=("name", "age", "city"),
                            scenario="row_competition", entity_fields=("name",))
    return pair, context


def _naturalness():
    return {"overall_status": "PASS", **dict.fromkeys(SCORES, 5),
            **dict.fromkeys(BOOLS, False), **{key: [] for key in LISTS},
            "brief_rationale": "Clear."}


class ControlledLLM:
    config = {"mode": "live"}

    def __init__(self, fused=None, evidence=None):
        sentences = ["Bob is 32 years old and lives in Lyon.",
                     "Alice is 31 years old and lives in Paris."]
        fused = fused or ("Bob is 32 years old and lives in Lyon, while Alice is "
                          "31 years old and lives in Paris.")
        evidence = evidence or [["Bob is 32 years old and lives in Lyon"],
                                ["Alice is 31 years old and lives in Paris"]]
        self.responses = [
            {"passages": sentences},
            {"text": fused, "sentence_evidence": evidence},
            {"status": "PASS", "issues": []},
            _naturalness(),
        ]
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, json.loads(user)))
        return SimpleNamespace(content=json.dumps(self.responses.pop(0)))

    def record_parser_error(self, message):
        pass


def test_sentence_fusion_contracts_are_internal_and_validated():
    request = SentenceFusionInput(("A.", "B."))
    result = SentenceFusionResult("A and B.", (("A",), ("B",)), {})
    assert request.rendering_mode == "controlled_sentence_fusion"
    assert result.text == "A and B."
    with pytest.raises(ValueError, match="INPUT_INVALID"):
        SentenceFusionInput(())


def test_controlled_sentence_fusion_preserves_order_and_hides_selection_roles():
    pair, context = _fixture()
    before = deepcopy(pair.to_dict())
    llm = ControlledLLM()
    fused = LLMFusion(
        llm, random_seed=1,
        rendering_mode="controlled_sentence_fusion").fuse(pair, context)

    assert fused.canonical_text.startswith("Bob is 32")
    system, payload = llm.calls[1]
    assert set(payload) == {"sentences"}
    serialized = json.dumps(payload).lower()
    for marker in ("target", "context", "gold", "distractor", "negative",
                   "selector", "lineage"):
        assert marker not in system.lower()
        assert marker not in serialized
    assert pair.to_dict() == before
    assert fused.gold_answer == pair.gold_answer
    assert fused.gold_lineage == pair.gold_lineage
    diagnostics = fused.audit_metadata["fusion"]["discourse_diagnostics"]
    assert diagnostics["original_sentence_count"] == 2
    assert diagnostics["final_sentence_count"] == 1
    assert diagnostics["forbidden_relation_markers"] == []


@pytest.mark.parametrize("text,evidence", [
    ("Bob is 33 years old and lives in Lyon, while Alice is 31 years old and lives in Paris.",
     [["Bob is 33 years old and lives in Lyon"],
      ["Alice is 31 years old and lives in Paris"]]),
    ("Carl is 32 years old and lives in Lyon, while Alice is 31 years old and lives in Paris.",
     [["Carl is 32 years old and lives in Lyon"],
      ["Alice is 31 years old and lives in Paris"]]),
])
def test_controlled_sentence_fusion_rejects_changed_numbers_and_entities(text, evidence):
    pair, context = _fixture()
    with pytest.raises(ValueError, match="FIELD_EVIDENCE"):
        LLMFusion(ControlledLLM(text, evidence), random_seed=1,
                  rendering_mode="controlled_sentence_fusion").fuse(pair, context)


def test_controlled_sentence_fusion_rejects_new_relation():
    pair, context = _fixture()
    text = ("Bob is 32 years old and lives in Lyon; later, Alice is 31 years old "
            "and lives in Paris.")
    evidence = [["Bob is 32 years old and lives in Lyon"],
                ["Alice is 31 years old and lives in Paris"]]
    with pytest.raises(ValueError, match="CONTROLLED_RELATION_INTRODUCED"):
        LLMFusion(ControlledLLM(text, evidence), random_seed=1,
                  rendering_mode="controlled_sentence_fusion").fuse(pair, context)


def test_existing_modes_and_negative_builder_behavior_remain_available():
    pair, context = _fixture()
    assert StructuredCodeFusion().generate(pair, context).fusion_method == "structured_code"
    llm = ControlledLLM()
    result = PostFusionWorkflow(
        negative_builder=NegativeBuilder(value_fields=["age"])
    , selector_policy="legacy_optional").run(pair, context, LLMFusion(
        llm, random_seed=1, rendering_mode="controlled_sentence_fusion"))
    assert result.competition_pair.gold_answer == {"age": 31}
    assert result.negatives[0].output == {"age": 32}
    assert result.negatives[0].input == result.competition_pair.canonical_text
