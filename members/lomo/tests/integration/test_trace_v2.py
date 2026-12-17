import json
from pathlib import Path

import yaml

from reverseie.pipeline import run
from reverseie.core import Fact
from reverseie.pairing.serializers import default_registry
from reverseie.trace import (DatasetInformationAggregator, InformationMetric, MetricRegistry,
                       StageTrace, load_full_trace)


def test_stage_trace_round_trip_and_metric_plugin(tmp_path):
    row=StageTrace("trace_1","source_1","S3_LEXICALIZATION",metrics=[InformationMetric("entropy","S3_LEXICALIZATION",available=False,unavailable_reason="NO_EXPLICIT_EXPRESSION_POOL")])
    path=tmp_path/"traces.jsonl";path.write_text(row.to_json()+"\n",encoding="utf-8")
    loaded=load_full_trace(path,"trace_1")
    assert loaded[0].metrics[0].unavailable_reason=="NO_EXPLICIT_EXPRESSION_POOL"
    registry=MetricRegistry();registry.register("field_count",lambda trace:InformationMetric("field_count",trace.stage,3))
    assert registry.calculate("field_count",row).value==3
    registry.register("broken",lambda trace:1/0)
    assert registry.calculate("broken",row).available is False


def test_dataset_aggregator_separates_dataset_scope():
    rows=[StageTrace("t1","s1","S0_SOURCE"),StageTrace("t1","s1","S1_NORMALIZATION"),StageTrace("t2","s2","S0_SOURCE",anomalies=["X"])]
    result=DatasetInformationAggregator().aggregate(rows)
    assert result["scope"]=="dataset" and result["sample_trace_count"]==2
    assert result["stage_counts"]["S0_SOURCE"]==2 and result["information_metrics"]==[]


def test_three_serializers_and_markdown_escaping():
    schema=["property_name","address"]
    rows=[{"property_name":"A|B","address":None}]
    markdown=default_registry.serialize("markdown_table",schema,rows)
    assert markdown.splitlines()==["| property_name | address |","| --- | --- |","| A\\|B |  |"]
    assert default_registry.validate("markdown_table",markdown)
    assert default_registry.serialize("direct_json_object",schema,rows)=={"property_name":"A|B","address":None}
    assert default_registry.serialize("columns_rows_json",schema,rows)=={"columns":schema,"rows":rows}


def test_pipeline_propagates_trace_and_final_pair_restores_full_trace(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname='test'\n", encoding="utf-8"
    )
    (tmp_path / "src" / "reverseie").mkdir(parents=True)
    root=Path(__file__).parents[2];cfg=yaml.safe_load((root/"configs/pipeline/production.yaml").read_text(encoding="utf-8"));cfg["output_root"]=str(tmp_path/"out")
    local=tmp_path/"production.yaml";local.write_text(yaml.safe_dump(cfg,allow_unicode=True),encoding="utf-8")
    for name in cfg["includes"].values():
        target=tmp_path/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((root/"configs/pipeline"/name).resolve().read_bytes())
    run(local)
    pair=json.loads((tmp_path/"out/final/train_pairs.jsonl").read_text(encoding="utf-8").splitlines()[0])
    traces=load_full_trace(tmp_path/"out/intermediate/pipeline_traces.jsonl",pair["trace_id"])
    assert pair["trace_id"] and {x.stage for x in traces}=={f"S{i}_{name}" for i,name in enumerate(["SOURCE","NORMALIZATION","FIELD_SELECTION","LEXICALIZATION","DISCOURSE","SURFACE","BINDING","JUDGE","TASK","PAIR"])}
    assert any(x.metadata.get("task_id")==pair["task_view_id"] for x in traces if x.stage=="S9_PAIR")
    source=json.loads((tmp_path/"out/intermediate/source_records.jsonl").read_text(encoding="utf-8").splitlines()[0])
    document=json.loads((tmp_path/"out/intermediate/generated_documents.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert source["trace_id"]==document["trace_id"]==pair["trace_id"]
    assert (tmp_path/"out/intermediate/dataset_information.json").exists()


def test_reject_trace_is_complete_without_metrics_crashing():
    from reverseie.trace import TraceBuilder, TraceContext
    context=TraceContext("trace_x","source_x","x","en");builder=TraceBuilder(context)
    class Source: source_id="source_x";domain="x";language="en";records=[{"a":1,"_record_key":"1"}];provenance={}
    builder.source_and_normalization(Source());builder.generation_failure("PROVIDER_ERROR")
    assert {x.stage for x in builder.rows}=={f"S{i}_{name}" for i,name in enumerate(["SOURCE","NORMALIZATION","FIELD_SELECTION","LEXICALIZATION","DISCOURSE","SURFACE","BINDING","JUDGE","TASK","PAIR"])}
    assert builder.rows[-1].status=="FAIL"


def test_provider_audit_is_exactly_locatable_by_trace_id(tmp_path):
    from reverseie.generation import LLMClient
    client=LLMClient({"model":"fixture-model","audit_dir":str(tmp_path)})
    client.calls=1;client.set_trace_context("trace_exact","source_exact","GENERATION_CALL",["S2_FIELD_SELECTION","S3_LEXICALIZATION","S4_DISCOURSE","S5_SURFACE"])
    response={"id":"r1","model":"fixture-model","choices":[{"message":{"content":"{}"},"finish_reason":"stop"}],"usage":{"completion_tokens":1}}
    client._audit(1,"hash",10,json.dumps(response),response,None,None,"system text","user text")
    audit=json.loads((tmp_path/"call_00001_attempt_1.json").read_text(encoding="utf-8"))
    assert audit["trace_id"]=="trace_exact" and audit["source_id"]=="source_exact"
    assert audit["system_prompt"]=="system text" and audit["user_prompt"]=="user text"
