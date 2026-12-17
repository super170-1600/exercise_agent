import json
from types import SimpleNamespace

import pytest

from reverseie.augmentation.fusion.validation import FusionValidator
from reverseie.core import TaskPair
from reverseie.quality.semantic_fusion_judge import (
    SemanticFusionJudge, parse_semantic_judgment,
)


def judgment(overall="PASS", **changes):
    value = {
        "target_preservation": "PASS",
        "target_binding": "PASS",
        "competition_interference": "PASS",
        "unsupported_fact": False,
        "missing_target_information": False,
        "overall": overall,
    }
    value.update(changes)
    return value


class LLM:
    config = {"mode": "live"}

    def __init__(self, response):
        self.response = response
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, json.loads(user)))
        return SimpleNamespace(content=json.dumps(self.response))


@pytest.mark.parametrize("text", [
    "The same invoice 536365 covered both products for customer 17850.",
    "Customer 17850 purchased both products under invoice 536365.",
])
def test_semantic_judge_allows_equivalent_invoice_and_customer_rewrites(text):
    llm = LLM(judgment())
    result = SemanticFusionJudge(llm).evaluate(
        [{"invoice_number": "536365", "customer_id": "17850"}], text,
        ("invoice_number", "customer_id"), {"task_type": "single_target"})
    assert result.passed
    assert llm.calls[0][1]["generated_text"] == text


def test_semantic_judge_rejects_unsupported_shipping_relation():
    value = judgment(
        "FAIL", competition_interference="FAIL", unsupported_fact=True)
    result = SemanticFusionJudge(LLM(value)).evaluate(
        [{"country": "United Kingdom"}], "The item was shipped to the United Kingdom.",
        ("country",), {})
    assert not result.passed
    assert result.error_codes == ("SEMANTIC_FUSION_FAILED",)


def test_semantic_judge_rejects_value_corruption():
    value = judgment(
        "FAIL", target_preservation="FAIL")
    result = SemanticFusionJudge(LLM(value)).evaluate(
        [{"quantity": 6}], "The quantity was 64.", ("quantity",), {})
    assert not result.passed


def test_semantic_judge_requires_consistent_structured_schema():
    with pytest.raises(ValueError, match="INCONSISTENT"):
        parse_semantic_judgment(json.dumps(
            judgment("PASS", missing_target_information=True)))


def test_hybrid_adapter_is_optional_and_legacy_validate_stays_strict():
    pair = TaskPair(
        "p", "g", "s", "retail", "en", "en", "Invoice 1.",
        "fixed_header", ["invoice_number"], {"invoice_number": "invoice_number"},
        "Return invoice_number as JSON.", "direct_json_object",
        {"invoice_number": "1"},
        [{"record_key": "r", "canonical_field": "invoice_number",
          "surface_field": "invoice_number", "value": "1", "evidence": "Invoice 1"}],
    )
    validator = FusionValidator()
    with pytest.raises(ValueError, match="FUSION_GOLD_EVIDENCE_MISSING"):
        validator.validate(pair, "The same invoice was numbered 1.")
    result = validator.semantic_validation_result(
        pair, "The same invoice was numbered 1.", [{"invoice_number": "1"}],
        SemanticFusionJudge(LLM(judgment())))
    assert result.passed
