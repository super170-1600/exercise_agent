import json
from types import SimpleNamespace

import pytest

from reverseie.pairing.tasks import InstructionContract, InstructionValidator, LLMFirstInstructionGenerator


def contract(serializer="direct_json_object", fields=("issue_date",)):
    return InstructionContract("information_extraction",fields,{field:field for field in fields},"fixed_header",serializer,"en","building_permit")


class LLM:
    def __init__(self, values): self.values=list(values);self.calls=0
    def complete(self, system, user):
        self.calls+=1;return SimpleNamespace(content=json.dumps({"instruction":self.values.pop(0),"style":"conversational"}))


def test_llm_instruction_pass():
    llm=LLM(["When was the permit formally issued? Return the result as JSON."])
    result=LLMFirstInstructionGenerator(llm,{"mode":"llm_first","max_retries":1}).generate(contract(),gold_values=("2006-04-26",),intent="permit",variant_index=1)
    assert result.source=="llm" and result.attempts==1 and not result.fallback_used


def test_retry_uses_second_valid_instruction():
    llm=LLM(["Tell me something.","When was the permit issued? Return JSON."])
    result=LLMFirstInstructionGenerator(llm,{"mode":"llm_first","max_retries":1}).generate(contract(),gold_values=("2006-04-26",),intent="permit",variant_index=2)
    assert result.source=="llm" and result.attempts==2 and llm.calls==2


def test_two_failures_use_template_fallback():
    llm=LLM(["Tell me something.","Still invalid."])
    result=LLMFirstInstructionGenerator(llm,{"mode":"llm_first","max_retries":1}).generate(contract(),gold_values=("2006-04-26",),intent="permit",variant_index=0)
    assert result.source=="template_fallback" and result.fallback_used and result.attempts==2


def test_gold_leakage_is_rejected():
    errors=InstructionValidator().validate("The total fee is $50.00; extract it and return JSON.",contract(fields=("total_fee",)),gold_values=(50.0,))
    assert "INSTRUCTION_GOLD_VALUE_LEAKAGE" in errors


def test_extra_field_hallucination_is_rejected():
    errors=InstructionValidator().validate("Extract the issue date and owner name. Return JSON.",contract(),gold_values=())
    assert "INSTRUCTION_EXTRA_FIELD:owner_name" in errors


def test_semantic_field_expression_passes():
    assert InstructionValidator().validate("When was the permit formally issued? Return JSON.",contract(),gold_values=())==[]


def test_serializer_conflict_is_rejected():
    errors=InstructionValidator().validate("When was the permit issued? Return a Markdown table.",contract(),gold_values=())
    assert "INSTRUCTION_SERIALIZER_CONFLICT" in errors


@pytest.mark.parametrize("policy",[
    "If missing, use an empty string.",
    "If any of them are missing, just leave the value as an empty string.",
    "Return null if absent.",
    "Infer the issue date if uncertain.",
    "Sort the results by issue date.",
    "Aggregate the values before returning them.",
])
def test_undefined_missing_inference_sorting_or_aggregation_policy_is_rejected(policy):
    instruction=f"When was the permit issued? Return JSON. {policy}"
    errors=InstructionValidator().validate(instruction,contract(),gold_values=())
    assert "INSTRUCTION_UNDEFINED_POLICY" in errors


def test_undefined_policy_causes_retry_then_template_fallback():
    invalid="When was the permit issued? Return JSON. If missing, use an empty string."
    llm=LLM([invalid,invalid])
    result=LLMFirstInstructionGenerator(llm,{"mode":"llm_first","max_retries":1}).generate(contract(),gold_values=("2006-04-26",),intent="permit",variant_index=0)
    assert result.source=="template_fallback" and result.attempts==2
    assert "INSTRUCTION_UNDEFINED_POLICY" in result.validation_errors


def test_instruction_v1_version_is_frozen():
    llm=LLM(["When was the permit issued? Return JSON."])
    result=LLMFirstInstructionGenerator(llm,{"mode":"llm_first","max_retries":1}).generate(contract(),gold_values=(),intent="permit",variant_index=0)
    assert result.generator_version == "instruction_v1"


@pytest.mark.parametrize("policy", [
    "若信息缺失，请使用空字符串。",
    "如果不存在就返回 N/A。",
    "不确定时推断最可能的值。",
    "按日期排序结果。",
    "汇总所有记录的数值。",
])
def test_undefined_chinese_policy_is_rejected(policy):
    zh_contract=InstructionContract("information_extraction",("issue_date",),{"issue_date":"issue_date"},"fixed_header","direct_json_object","zh","building_permit")
    errors=InstructionValidator().validate(f"提取 issue_date 并返回 JSON。{policy}",zh_contract,gold_values=())
    assert "INSTRUCTION_UNDEFINED_POLICY" in errors
