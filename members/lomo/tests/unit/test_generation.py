import json

import pytest

from reverseie.generation import LLMCompletion, TextGenerator
from reverseie.core import Fact, GenerationError, GenerationResult, SourceItem


class FakeLLM:
    def __init__(self, content):
        self.content = content
        self.user_prompt = None
        self.parser_error = None

    def complete(self, system, user):
        self.user_prompt = json.loads(user)
        return LLMCompletion(self.content, "stop", "debug only", {}, "req", "model", 1, 4096)

    def record_parser_error(self, stage):
        self.parser_error = stage


def source():
    return SourceItem("s1", "education", "en", [{
        "student_name": "Maya Chen",
        "attendance_rate": 87,
        "review_date": "2025-07-06",
        "_record_key": "internal-1",
    }])


def test_schema_is_generated_from_models_and_values_bind_to_source():
    content = json.dumps({
        "canonical_text": "Maya Chen had 87% attendance at the 2025-07-06 review.",
        "facts": [{
            "fact_id": "f1",
            "record_key": "record_1",
            "canonical_field": "attendance_rate",
            "value": 87,
            "evidence": "87%",
            "semantic_type": "integer",
        }],
    })
    llm = FakeLLM(content)
    document = TextGenerator({"mode": "live", "system_prompt": "strict"}, llm).generate(source())
    assert llm.user_prompt["output_schema"] == GenerationResult.json_schema()
    assert llm.user_prompt["output_schema"]["properties"]["facts"]["items"] == Fact.json_schema()
    assert document.facts[0].record_key == "internal-1"
    assert document.facts[0].value == source().records[0]["attendance_rate"]
    assert len(document.field_bindings) == 3
    assert {binding.status for binding in document.field_bindings} == {"SUPPORTED", "OMITTED"}
    assert next(binding for binding in document.field_bindings if binding.canonical_field == "attendance_rate").status == "SUPPORTED"


def test_model_cannot_change_source_value():
    content = json.dumps({
        "canonical_text": "Maya Chen had 99% attendance.",
        "facts": [{
            "fact_id": "f1",
            "record_key": "record_1",
            "canonical_field": "attendance_rate",
            "value": 99,
            "evidence": "99%",
            "semantic_type": "integer",
        }],
    })
    llm = FakeLLM(content)
    document = TextGenerator({"mode": "live", "system_prompt": "strict"}, llm).generate(source())
    assert document.facts == []
    binding = next(binding for binding in document.field_bindings if binding.canonical_field == "attendance_rate")
    assert binding.status == "CONFLICTED"
    assert binding.reason == "SOURCE_VALUE_MISMATCH"
    assert llm.parser_error is None


def test_invalid_json_has_distinct_reason():
    llm = FakeLLM("```json\n{}\n```")
    with pytest.raises(GenerationError, match="GENERATION_INVALID_JSON"):
        TextGenerator({"mode": "live", "system_prompt": "strict"}, llm).generate(source())
    assert llm.parser_error == "GENERATION_INVALID_JSON"
