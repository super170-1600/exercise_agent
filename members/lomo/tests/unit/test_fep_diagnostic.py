import pytest
import json
from types import SimpleNamespace
from reverseie.augmentation.fep import FEPSelector
from reverseie.generation import TextGenerator
from reverseie.core import Fact,GeneratedDocument,SourceItem
from reverseie.trace import TraceBuilder,TraceContext

FEP="data/generated/fep/fep_v3_domain_aware_high45.json"
def source():return SourceItem("stable-source","affordable_housing","en",[{"address":"1 Main St","_record_key":"1"}])

def test_off_mode_does_not_add_prompt_guidance():
    class LLM:
        config={"mode":"live"}
        def set_trace_context(self,*a):pass
        def complete(self,s,u):self.prompt=json.loads(u);return SimpleNamespace(content=json.dumps({"canonical_text":"The property is at 1 Main St.","facts":[{"fact_id":"f1","record_key":"record_1","canonical_field":"address","value":"1 Main St","evidence":"1 Main St"}]}))
    llm=LLM();TextGenerator({"mode":"live","system_prompt":"x","fep_mode":"off"},llm).generate(source());assert "field_expression_guidance" not in llm.prompt

def test_selector_is_reproducible_and_excludes_review(fep_pool):
    a=FEPSelector(fep_pool,"lexical").select(source());b=FEPSelector(fep_pool,"lexical").select(source());assert a==b
    raw=json.load(open(fep_pool,encoding="utf-8"));review={x["expression"] for p in raw["pools"] for x in p["review_candidates"]}
    assert all(x["sampled_expression"] not in review for x in a)

def test_lexical_description_selection_contains_both_cues(fep_pool):
    row=FEPSelector(fep_pool,"lexical_description").select(source())[0];assert row["sampled_expression"] and row["sampled_description"]

def test_trace_records_sampled_expression(fep_pool):
    cue=FEPSelector(fep_pool,"lexical").select(source())[0];fact=Fact("f","1","address","1 Main St","1 Main St")
    doc=GeneratedDocument(source().source_id,"The property address is 1 Main St.",[fact],generation_metadata={"fep_guidance":[cue]})
    b=TraceBuilder(TraceContext("t","s","affordable_housing","en"),{});b.generation(source(),doc);row=next(x for x in b.rows if x.stage=="S3_LEXICALIZATION").outputs["lexicalizations"][0]
    assert row["sampled_expression"]==cue["sampled_expression"] and row["realization_status"] in {"EXACT","NOT_EXACT"}


@pytest.fixture
def fep_pool(tmp_path):
    """Exercise sampling independently of ignored research data."""
    path = tmp_path / "fep.json"
    path.write_text(json.dumps({"metadata": {"version": "test"}, "pools": [{
        "field_id": "affordable_housing.address",
        "field_concept": {"en": "address"},
        "lexical_bag": [
            {"expression": "address", "eligible_for_sampling": True},
            {"expression": "review only", "eligible_for_sampling": False}],
        "description_pool": [{"expression": "property location", "eligible_for_sampling": True}],
        "review_candidates": [{"expression": "review only"}],
    }]}), encoding="utf-8")
    return path
