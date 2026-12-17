from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from reverseie.application import PostFusionWorkflow
from reverseie.augmentation.fusion import BaseRecordRenderer, LLMFusion, build_context
from reverseie.core import TaskPair
from reverseie.core.contracts import (
    CompetitionSentenceFusionInput,
    CompetitionSentenceFusionResult,
)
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
            "brief_rationale": "Clear.", "ie_training_suitability_score": 5}


class Renderer:
    def __init__(self):
        self.calls = []

    def render(self, source_id, domain, language, records, required_surfaces):
        self.calls.append((source_id, domain, language, deepcopy(records),
                           deepcopy(required_surfaces)))
        return ["Bob is 32 years old and lives in Lyon.",
                "Alice is 31 years old and lives in Paris."]


class LLM:
    config = {"mode": "live"}

    def __init__(self, text=None, evidence=None):
        text = text or ("Bob is 32 years old and lives in Lyon, while Alice is "
                        "31 years old and lives in Paris.")
        evidence = evidence or [["Bob is 32 years old and lives in Lyon"],
                                ["Alice is 31 years old and lives in Paris"]]
        self.responses = [
            {"text": text, "sentence_evidence": evidence},
            {"status": "PASS", "issues": []},
            _naturalness(),
        ]
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, json.loads(user)))
        return SimpleNamespace(content=json.dumps(self.responses.pop(0)))

    def record_parser_error(self, message):
        pass


def test_base_record_renderer_uses_one_shared_text_generator_path():
    calls = []

    class Generator:
        def generate(self, source, extra_rules=None):
            calls.append((source, tuple(extra_rules)))
            record = source.records[0]
            return SimpleNamespace(canonical_text=f"{record['name']} is {record['age']}.")

    renderer = BaseRecordRenderer(Generator())
    rows = [{"name": "Alice", "age": 31}, {"name": "Bob", "age": 32}]
    cells = [[("name", "name", "Alice"), ("age", "age", "31")],
             [("name", "name", "Bob"), ("age", "age", "32")]]
    assert renderer.render("s", "people", "en", rows, cells) == [
        "Alice is 31.", "Bob is 32."]
    assert len(calls) == 2
    assert calls[0][1][0] == calls[1][1][0]


def test_competition_fusion_is_role_free_and_preserves_parent_gold_and_order():
    pair, context = _fixture()
    pair_before, context_before = deepcopy(pair.to_dict()), deepcopy(context.to_dict())
    renderer, llm = Renderer(), LLM()
    fused = LLMFusion(
        llm, random_seed=1, rendering_mode="competition_sentence_fusion",
        base_renderer=renderer).fuse(pair, context)
    assert renderer.calls[0][3][0]["name"] == "Bob"
    system, payload = llm.calls[0]
    assert set(payload) == {"sentences"}
    for marker in ("target", "context", "gold", "selector", "lineage",
                   "distractor", "negative"):
        assert marker not in system.lower()
        assert marker not in json.dumps(payload).lower()
    assert pair.to_dict() == pair_before
    assert context.to_dict() == context_before
    assert fused.gold_answer == pair.gold_answer
    audit = fused.audit_metadata["fusion"]["discourse_diagnostics"]
    assert audit["before_length"] == 79
    assert audit["after_length"] == len(fused.canonical_text)
    assert audit["forbidden_relation_hits"] == 0


@pytest.mark.parametrize("text,evidence", [
    ("Bob is 33 years old and lives in Lyon, while Alice is 31 years old and lives in Paris.",
     [["Bob is 33 years old and lives in Lyon"],
      ["Alice is 31 years old and lives in Paris"]]),
    ("Carl is 32 years old and lives in Lyon, while Alice is 31 years old and lives in Paris.",
     [["Carl is 32 years old and lives in Lyon"],
      ["Alice is 31 years old and lives in Paris"]]),
])
def test_competition_fusion_rejects_changed_number_or_entity(text, evidence):
    pair, context = _fixture()
    with pytest.raises(ValueError, match="FIELD_EVIDENCE"):
        LLMFusion(LLM(text, evidence), random_seed=1,
                  rendering_mode="competition_sentence_fusion",
                  base_renderer=Renderer()).fuse(pair, context)


def test_competition_fusion_rejects_illegal_relation():
    pair, context = _fixture()
    text = ("Bob is 32 years old and lives in Lyon; later, Alice is 31 years old "
            "and lives in Paris.")
    with pytest.raises(ValueError, match="COMPETITION_RELATION_INTRODUCED"):
        LLMFusion(
            LLM(text), random_seed=1,
            rendering_mode="competition_sentence_fusion",
            base_renderer=Renderer()).fuse(pair, context)


def test_competition_fusion_keeps_negative_builder_behavior():
    pair, context = _fixture()
    result = PostFusionWorkflow(
        negative_builder=NegativeBuilder(value_fields=["age"])
    , selector_policy="legacy_optional").run(pair, context, LLMFusion(
        LLM(), random_seed=1, rendering_mode="competition_sentence_fusion",
        base_renderer=Renderer()))
    assert result.competition_pair.gold_answer == {"age": 31}
    assert result.negatives[0].output == {"age": 32}
    assert result.negatives[0].input == result.competition_pair.canonical_text


def test_competition_contracts_are_internal_and_validate_shape():
    request = CompetitionSentenceFusionInput(("A.", "B."))
    result = CompetitionSentenceFusionResult("A and B.", 1, {"sentence_count": 1})
    assert len(request.sentences) == 2 and result.sentence_count == 1
    with pytest.raises(ValueError, match="INPUT_INVALID"):
        CompetitionSentenceFusionInput(())
