from copy import deepcopy
import pytest
from reverseie.core import TaskPair
from reverseie.task import TaskSpecification, scope_instruction, InstructionValidator
from reverseie.augmentation.fusion import build_context, StructuredCodeFusion
from reverseie.supervision import PositiveBuilder, NegativeBuilder


def fixture(selector=True):
    rows=[{"StockCode":"85123A","UnitPrice":"2.55"},{"StockCode":"71053","UnitPrice":"3.39"}]
    spec=TaskSpecification("single_target",["133"],{"StockCode":"85123A"} if selector else {},["UnitPrice"],"target",
                           {"serializer":"direct_json_object","schema":{"UnitPrice":"UnitPrice"}})
    pair=TaskPair("p","g","s","retail","en","en","StockCode 85123A has UnitPrice 2.55.","fixed_header",["UnitPrice"],
        {"UnitPrice":"UnitPrice"},scope_instruction("Extract UnitPrice as JSON.",spec,"en"),"direct_json_object",{"UnitPrice":"2.55"},
        [{"record_key":"133","canonical_field":"UnitPrice","surface_field":"UnitPrice","value":"2.55","evidence":"2.55"}],
        audit_metadata={"task_spec":spec.to_dict()})
    return pair, rows, spec


def test_single_instruction_and_competition_share_target_spec():
    pair,rows,spec=fixture()
    assert InstructionValidator().validate(pair.instruction,spec)==[]
    assert InstructionValidator().validate("Extract UnitPrice as JSON.",spec)
    context=build_context(pair,rows,{"133":rows[0]},scenario="row_competition")
    assert context.context_records==[rows[1]]
    sample=StructuredCodeFusion().generate(pair,context)
    positive=PositiveBuilder().build(sample,pair)
    negative=NegativeBuilder(value_fields=["UnitPrice"]).build(sample,positive)[0]
    assert positive.gold_answer=={"UnitPrice":"2.55"}
    assert negative.output=={"UnitPrice":"3.39"}
    assert negative.input==positive.canonical_text


def test_no_selector_disables_competition():
    pair,rows,spec=fixture(False)
    context=build_context(pair,rows,{"133":rows[0]},scenario="row_competition")
    assert context.scenario=="no_competition" and not context.context_records
    assert context.source_lineage["competition_disabled_reason"]=="TASK_SELECTOR_MISSING"


def test_multi_target_instruction_requests_all_records():
    spec=TaskSpecification("multi_target",[133,134],{"mode":"all_records"},["UnitPrice"],"all_records",{})
    instruction=scope_instruction("Extract UnitPrice as JSON.",spec,"en")
    assert "all records" in instruction
    assert InstructionValidator().validate(instruction,spec)==[]
    assert not spec.competition_enabled


@pytest.mark.parametrize("mutation",["record","value","selector"])
def test_spec_gold_and_target_disagreement_rejected(mutation):
    pair,rows,spec=fixture()
    if mutation=="record": pair.gold_lineage[0]["record_key"]="wrong"
    if mutation=="value": pair.gold_lineage[0]["value"]="99"
    if mutation=="selector": pair.audit_metadata["task_spec"]["target_selector"]={"StockCode":"71053"}
    with pytest.raises(ValueError,match="TASK_SPEC"):
        build_context(pair,rows,{"133":rows[0]},scenario="row_competition")


def test_direct_json_sorted_export_remains_fusable():
    import json
    pair,rows,spec=fixture()
    pair.selected_canonical_fields=["UnitPrice","StockCode"]
    pair.surface_schema={"UnitPrice":"UnitPrice","StockCode":"StockCode"}
    pair.gold_answer={"UnitPrice":"2.55","StockCode":"85123A"}
    pair.gold_lineage.append({"record_key":"133","canonical_field":"StockCode","surface_field":"StockCode","value":"85123A","evidence":"85123A"})
    pair.audit_metadata["task_spec"]["target_fields"]=pair.selected_canonical_fields
    pair.audit_metadata["task_spec"]["output_format"]["schema"]=pair.surface_schema
    pair=TaskPair(**json.loads(json.dumps(pair.to_dict(),sort_keys=True)))
    before=deepcopy(pair.to_dict())
    context=build_context(pair,rows,{"133":rows[0]})
    positive=PositiveBuilder().build(StructuredCodeFusion().generate(pair,context),pair)
    assert positive.gold_answer==before["gold_answer"]
    assert list(positive.gold_answer)==list(before["gold_answer"])
    assert pair.to_dict()==before
