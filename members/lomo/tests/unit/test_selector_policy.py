from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from reverseie.core.contracts import SelectionConstraint, SelectionSpec
from reverseie.pairing.selectors import SelectorPolicy, validate_selection
from reverseie.pairing.tasks import InstructionContract, LLMFirstInstructionGenerator
from reverseie.task import TaskSpecification, scope_instruction, InstructionValidator


def spec():
    return TaskSpecification("single_target", ["r"], {"invoice": "A", "stock": "X"},
                             ["price"], "target", {"serializer": "direct_json_object"})


def test_full_selector_compatibility_and_schema():
    task = spec()
    before = deepcopy(task.to_dict())
    selection = SelectorPolicy().select(task, {"invoice": "A", "stock": "X"}, [])
    assert scope_instruction("Extract price as JSON.", selection, "en") == scope_instruction("Extract price as JSON.", task, "en")
    assert task.to_dict() == before
    assert set(before) == {"task_type", "target_records", "target_selector", "target_fields", "extraction_scope", "output_format"}
    assert SelectionSpec.from_dict(json.loads(json.dumps(selection.to_dict()))) == selection


def test_reduction_and_ambiguity():
    target = {"invoice": "A", "stock": "X"}
    contexts = [{"invoice": "A", "stock": "Y"}]
    selection = SelectorPolicy("reduced_selector").select(spec(), target, contexts)
    assert selection.constraints == (SelectionConstraint("stock", "X"),)
    assert validate_selection(selection, target, contexts) == 1
    with pytest.raises(ValueError, match="NOT_UNIQUE:2"):
        validate_selection(SelectionSpec((SelectionConstraint("invoice", "A"),)), target, contexts)


def test_full_fallback_and_unknown_candidates():
    target = {"invoice": "A", "stock": "X"}
    contexts = [{"invoice": "A", "stock": "Y"}, {"invoice": "B", "stock": "X"}]
    selection = SelectorPolicy("reduced_selector").select(spec(), target, contexts)
    assert selection.policy == "full_selector"
    assert selection.metadata["fallback_reason"] == "no_unique_reduction"
    assert len(selection.constraints) == 2
    assert SelectorPolicy("reduced_selector").select(spec(), target).metadata["fallback_reason"] == "candidate_set_unavailable"


@pytest.mark.parametrize("contexts", [[{"invoice": "A", "stock": "X"}], [{"invoice": "A", "stock": "X", "extra": 1}]])
def test_duplicate_identity_rejected(contexts):
    with pytest.raises(ValueError, match="NOT_UNIQUE"):
        SelectorPolicy("reduced_selector").select(spec(), {"invoice": "A", "stock": "X"}, contexts)


def test_zero_and_wrong_target_and_invalid_configuration():
    target = {"invoice": "A", "stock": "X"}
    with pytest.raises(ValueError, match="NOT_UNIQUE:0"):
        validate_selection(SelectionSpec((SelectionConstraint("invoice", "B"),)), target, [])
    with pytest.raises(ValueError, match="NOT_UNIQUE:1"):
        validate_selection(SelectionSpec((SelectionConstraint("invoice", "B"),)), target, [{"invoice": "B"}])
    with pytest.raises(ValueError, match="POLICY_INVALID"):
        SelectorPolicy("typo")
    with pytest.raises(ValueError, match="IDENTITY_CONFLICT"):
        SelectorPolicy().select(spec(), {"invoice": "wrong", "stock": "X"}, [])


@pytest.mark.parametrize("response", ["Extract price as JSON.", 'Extract price as JSON for invoice = "A".', "Return text."])
def test_llm_payload_projection_and_template_fallback(response):
    selection = SelectionSpec((SelectionConstraint("stock", "X"),), "reduced_selector")
    payloads = []
    class LLM:
        def complete(self, system, user):
            payloads.append(json.loads(user))
            return SimpleNamespace(content=json.dumps({"instruction": response}))
    contract = InstructionContract("information_extraction", ("price",), {"price": "price"},
                                   "fixed_header", "direct_json_object", "en", "retail",
                                   task_spec=spec().to_dict(), selection_spec=selection)
    result = LLMFirstInstructionGenerator(LLM(), {"mode": "llm_first", "max_retries": 0}).generate(
        contract, gold_values=("A", "X", 42), intent="record", variant_index=0)
    assert '"A"' not in json.dumps(payloads)
    assert "target_selector" not in json.dumps(payloads)
    assert "task_spec" not in payloads[0]["contract"]
    assert 'invoice = "A"' not in result.instruction
    assert 'stock = "X"' in result.instruction
    assert InstructionValidator().validate(result.instruction, selection) == []
    assert InstructionValidator().validate(result.instruction, spec())
    if response != "Extract price as JSON.":
        assert result.source == "template_fallback"


def test_multitarget_scope_compatibility():
    task = replace(spec(), task_type="multi_target", target_records=["a", "b"],
                   target_selector={"mode": "all_records"}, extraction_scope="all_records")
    selection = SelectorPolicy().select(task, {}, [])
    assert InstructionValidator().validate(scope_instruction("Extract price as JSON.", selection, "en"), selection) == []


def test_validator_rejects_extra_and_conflicting_conditions():
    selection = SelectionSpec((SelectionConstraint("stock", "X"),), "reduced_selector")
    instruction = scope_instruction("Extract price as JSON.", selection, "en")
    assert InstructionValidator().validate(instruction + ' invoice = "A".', selection)
    assert InstructionValidator().validate(instruction + ' stock = "Y".', selection)
