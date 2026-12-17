import json

import pytest

from reverseie.core import Fact, FieldBinding, GeneratedDocument, SourceItem
from reverseie.generation.robust_generator import TextGenerator
from reverseie.quality.entropy import (
    assess_document,
    bag_coverage,
    expression_of,
    field_entropy,
    global_entropy,
    surprisal,
)


def bags():
    return {
        "occupation": {
            "expressions": ["occupation", "line of work"],
            "probs": [0.8, 0.2],
        }
    }


def test_entropy_metrics_and_expression_lookup():
    store = bags()
    assert global_entropy("one two three four") == pytest.approx(1.0)
    assert expression_of("Her line of work was management.", "occupation", store) == "line of work"
    assert surprisal("Her line of work was management.", "occupation", store) == pytest.approx(2.321928, rel=1e-5)
    assert 0 < field_entropy("occupation", store) < 1
    coverage = bag_coverage("Her occupation was management.", ["occupation"], store)
    assert coverage["coverage"] == 1.0


def test_assess_document_marks_common_expression_low_information():
    source = SourceItem("s1", "bank", "en", [{"occupation": "management", "_record_key": "1"}])
    document = GeneratedDocument("s1", "Her occupation was management.", [])
    low, details = assess_document(document, source, bags(), p_max=0.30)
    assert low[0]["field"] == "occupation"
    assert details[0]["p"] == 0.8


def test_entropy_gate_retries_with_a_rare_cue(tmp_path, monkeypatch):
    bag_path = tmp_path / "bags.json"
    bag_path.write_text(json.dumps(bags()), encoding="utf-8")
    config = {
        "mode": "live",
        "fep_mode": "off",
        "entropy_gate": {
            "enabled": True,
            "bags": str(bag_path),
            "p_max": 0.30,
            "max_retry": 1,
            "seed": 42,
        },
    }
    generator = TextGenerator(config, object())
    source = SourceItem("s1", "bank", "en", [{"occupation": "management", "_record_key": "1"}])
    texts = iter(("Her occupation was management.", "Her line of work was management."))

    def fake_once(source, trace_context=None, fep_guidance=None, extra_rules=None, reference_text=None, reference_meta=None):
        text = next(texts)
        fact = Fact("f1", "1", "occupation", "management", "management")
        binding = FieldBinding("1", "occupation", "management", "SUPPORTED", "management", fact_id="f1")
        return GeneratedDocument("s1", text, [fact], [binding])

    monkeypatch.setattr(generator, "_generate_once", fake_once)
    result = generator.generate(source)
    assert result.canonical_text == "Her line of work was management."
    assert result.generation_metadata["entropy_gate"]["rounds"] == 2
    assert result.generation_metadata["entropy_gate"]["triggered"] is False
