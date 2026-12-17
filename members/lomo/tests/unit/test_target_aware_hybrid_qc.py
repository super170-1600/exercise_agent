import json
from types import SimpleNamespace

from reverseie.augmentation.fusion.validation import FusionValidator
from reverseie.core import TaskPair
from reverseie.quality import SemanticFusionJudge


class FixedJudgeLLM:
    config = {"mode": "live"}

    def __init__(self, judgment):
        self.judgment = judgment
        self.payload = None

    def complete(self, _system, user):
        self.payload = json.loads(user)
        return SimpleNamespace(content=json.dumps(self.judgment))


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


def pair():
    return TaskPair(
        "p", "g", "s", "retail", "en", "en", "Invoice 100 contains A.",
        "fixed_header", ["invoice_number", "product"],
        {"invoice_number": "invoice_number", "product": "product"},
        "Return JSON.", "direct_json_object",
        {"invoice_number": "100", "product": "A"},
        [{"record_key": "target", "canonical_field": field,
          "surface_field": field, "value": value, "evidence": str(value)}
         for field, value in {"invoice_number": "100", "product": "A"}.items()],
    )


def validate(text, records, semantic=None):
    llm = FixedJudgeLLM(semantic or judgment())
    result = FusionValidator().semantic_validation_result(
        pair(), text, records, SemanticFusionJudge(llm))
    return result, llm


def test_competition_fields_may_be_missing_when_target_is_recoverable():
    result, llm = validate("Invoice 100 contains product A.", [
        {"invoice_number": "100", "product": "A"},
        {"invoice_number": "200", "product": "B", "quantity": 9},
    ])
    assert result.passed
    assert llm.payload["competition_records"] == [
        {"invoice_number": "200", "product": "B"}]


def test_competition_interference_that_changes_target_binding_fails():
    result, _ = validate(
        "Invoice 100 links product A to the competition attribute.",
        [{"invoice_number": "100", "product": "A"}, {"invoice_number": "200", "product": "B"}],
        judgment("FAIL", target_binding="FAIL", competition_interference="FAIL"),
    )
    assert not result.passed


def test_missing_target_field_fails_before_semantic_judge():
    result, llm = validate("Product A is listed.", [
        {"invoice_number": "100", "product": "A"},
        {"invoice_number": "200", "product": "B"},
    ])
    assert not result.passed
    assert "FUSION_TARGET_VALUE_MISSING" in result.error_codes
    assert llm.payload is None


def test_unsupported_relation_stays_a_hard_failure():
    result, _ = validate("Product A under invoice 100 was shipped to France.", [
        {"invoice_number": "100", "product": "A"},
    ])
    assert not result.passed
    assert "FUSION_UNSUPPORTED_RELATION" in result.error_codes
