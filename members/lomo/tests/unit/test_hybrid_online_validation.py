import json
from types import SimpleNamespace

from reverseie.augmentation.fusion.validation import FusionValidator
from reverseie.core import TaskPair
from reverseie.quality import SemanticFusionJudge


class RuleLLM:
    config = {"mode": "live"}

    def complete(self, _system, user):
        payload = json.loads(user)
        text = payload["generated_text"].casefold()
        records = [payload["target_gold"], *payload["competition_records"]]
        relation = any(word in text for word in ("shipped", "delivered", "originated"))
        same_conflict = ("same invoice" in text and
                         len({row.get("invoice_number") for row in records}) > 1)
        swap = (len(records) == 2 and records[0].get("product") == "A"
                and "a with code 002" in text)
        failed = relation or same_conflict or swap
        result = {
            "target_preservation": "PASS",
            "target_binding": "FAIL" if swap else "PASS",
            "competition_interference": "FAIL" if swap or same_conflict else "PASS",
            "unsupported_fact": relation or same_conflict,
            "missing_target_information": False,
            "overall": "FAIL" if failed else "PASS",
        }
        return SimpleNamespace(content=json.dumps(result))


def judge(records, text, fields):
    return SemanticFusionJudge(RuleLLM()).evaluate(records, text, fields, {})


def hybrid(records, text, fields):
    first = records[0]
    pair = TaskPair(
        "p", "g", "s", "test", "en", "en", "Base text.", "fixed_header",
        list(fields), {field: field for field in fields}, "Return fields as JSON.",
        "direct_json_object", {field: first[field] for field in fields},
        [{"record_key": "0", "canonical_field": field, "surface_field": field,
          "value": first[field], "evidence": str(first[field])} for field in fields])
    return FusionValidator().semantic_validation_result(
        pair, text, records, SemanticFusionJudge(RuleLLM()))


def test_same_invoice_semantic_compression_is_accepted():
    records = [{"invoice_number": "536365", "product": "A"},
               {"invoice_number": "536365", "product": "B"}]
    assert hybrid(records, "A and B were listed on the same invoice 536365.",
                  ("invoice_number", "product")).passed


def test_conflicting_invoices_cannot_be_compressed_as_same_invoice():
    records = [{"invoice_number": "100", "product": "A"},
               {"invoice_number": "200", "product": "B"}]
    assert not hybrid(records, "A and B were both under the same invoice.",
                      ("invoice_number", "product")).passed


def test_entity_code_swap_is_rejected():
    records = [{"product": "A", "stock_code": "001"},
               {"product": "B", "stock_code": "002"}]
    assert not hybrid(records, "A with code 002 and B with code 001 were listed.",
                      ("product", "stock_code")).passed


def test_unsupported_shipping_relation_is_rejected():
    records = [{"product": "A", "country": "United Kingdom"}]
    result = hybrid(records, "A was shipped to the United Kingdom.",
                    ("product", "country"))
    assert not result.passed
    assert "FUSION_UNSUPPORTED_RELATION" in result.error_codes
