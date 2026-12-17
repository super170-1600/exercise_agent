import json
from pathlib import Path

import pytest

from reverseie.config import load_experiment_config
from reverseie.core import GenerationError, SourceItem
from reverseie.generation import LLMCompletion, TextGenerator
from reverseie.generation.prompts import DEFAULT_SYSTEM_PROMPT
from reverseie.pairing.tasks import GoldBuilder
from reverseie.quality import EvidenceChecker


class FakeLLM:
    def __init__(self, facts):
        self.facts = facts

    def complete(self, system, user):
        self.system, self.user = system, json.loads(user)
        return LLMCompletion(json.dumps({"canonical_text": "Maya attended.", "facts": self.facts}),
                             "stop", "", {}, "req", "model", 1, 4096)


def test_production_base_prompt_and_evidence():
    config = load_experiment_config("configs/pipeline/production.yaml")["generation"]
    config["mode"] = "live"
    source = SourceItem("s", "education", "en", [{"name": "Maya", "_record_key": "k"}])
    llm = FakeLLM([{"fact_id": "f", "record_key": "record_1", "canonical_field": "name",
                    "value": "Maya", "evidence": "Maya"}])
    document = TextGenerator(config, llm).generate(source, reference_text="A school report.")
    assert llm.system == DEFAULT_SYSTEM_PROMPT
    assert llm.user["reference_text"] == "A school report."
    assert document.field_bindings[0].status == "SUPPORTED"
    omitted = TextGenerator(config, FakeLLM([])).generate(source)
    assert omitted.field_bindings[0].status == "OMITTED"
    assert omitted.facts == []
    for records in ([], source.records * 2):
        with pytest.raises(GenerationError, match="BASE_REQUIRES_SINGLE_RECORD"):
            TextGenerator(config, llm).generate(SourceItem("s", "education", "en", records))


def test_all_formal_generation_profiles_use_canonical_base_prompt():
    for path in Path("configs/models").glob("generation*.yaml"):
        config = load_experiment_config(path)
        assert config["require_full_coverage"] is False, path
        assert config["single_record"] is True, path
        assert "system_prompt" not in config, path
        assert "rules" not in config, path


def test_omitted_and_conflicted_fields_do_not_enter_gold():
    config = load_experiment_config("configs/pipeline/production.yaml")["generation"]
    config["mode"] = "live"
    source = SourceItem("s", "education", "en", [{
        "name": "Maya", "attendance_rate": 87, "review_date": "2025-07-06",
        "_record_key": "k",
    }])
    reported = [
        {"fact_id": "f1", "record_key": "record_1", "canonical_field": "name",
         "value": "Maya", "evidence": "Maya"},
        {"fact_id": "f2", "record_key": "record_1", "canonical_field": "attendance_rate",
         "value": 99, "evidence": "Maya"},
    ]
    document = TextGenerator(config, FakeLLM(reported)).generate(source)
    assert {binding.canonical_field: binding.status for binding in document.field_bindings} == {
        "name": "SUPPORTED", "attendance_rate": "CONFLICTED", "review_date": "OMITTED",
    }
    supported, rejected = EvidenceChecker().supported(document)
    assert rejected == []
    assert [fact.canonical_field for fact in supported] == ["name"]
    gold, lineage = GoldBuilder().build(supported, {"name": "name"}, "direct_json_object")
    assert gold == {"name": "Maya"}
    assert [row["canonical_field"] for row in lineage] == ["name"]
