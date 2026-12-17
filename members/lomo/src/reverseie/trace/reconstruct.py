from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from typing import Any

from .core import InformationMetric, StageTrace, TraceContext, TraceDiagnosis

SENTENCES = re.compile(r"(?<=[.!?。！？])\s+")
TOKENS = re.compile(r"\w+", re.UNICODE)

def _semantic(value: Any, configured_type=None, normalization_reason=None) -> str:
    if isinstance(value, bool): return "boolean"
    if isinstance(value, (int, float)) and not isinstance(value, bool): return "number"
    if configured_type == "boolean": return "boolean"
    if configured_type in {"integer","number"}: return "number"
    if configured_type == "date": return "date"
    if normalization_reason and "VALUE_MAP" in normalization_reason: return "enum"
    text=str(value)
    try: datetime.fromisoformat(text.replace("Z", "+00:00")); return "date"
    except ValueError: pass
    if len(text) > 160: return "long_text"
    if len(text) <= 40: return "short_text"
    return "unknown"

def _ngram_repeat(tokens, size):
    grams=[tuple(tokens[i:i+size]) for i in range(max(0,len(tokens)-size+1))]
    return 0.0 if not grams else (len(grams)-len(set(grams)))/len(grams)

def _conflict_category(binding):
    source=binding.source_value;evidence=binding.evidence
    if evidence is None: return "UNKNOWN"
    raw=str(source);seen=str(evidence)
    if raw.casefold()==seen.casefold() and raw!=seen: return "CASE_ONLY"
    if "".join(raw.split())=="".join(seen.split()) and raw!=seen: return "WHITESPACE_ONLY"
    if isinstance(source,bool): return "BOOLEAN_EQUIVALENCE"
    try:
        datetime.fromisoformat(raw.replace("Z","+00:00"));return "DATE_EQUIVALENCE"
    except ValueError: pass
    if binding.reason=="SOURCE_VALUE_MISMATCH": return "TRUE_VALUE_MISMATCH"
    if binding.reason=="EVIDENCE_NOT_SUPPORTED": return "NORMALIZATION_MISMATCH"
    return "UNKNOWN"

class TraceBuilder:
    """Reconstructs logical S0-S9 state without adding provider calls."""
    def __init__(self, context: TraceContext, expression_pools=None):
        if expression_pools is None:
            from reverseie.augmentation.expression_pool.store import load_clean_pools
            try: expression_pools=load_clean_pools()
            except (FileNotFoundError, ValueError, json.JSONDecodeError): expression_pools={}
        self.context=context; self.rows=[];self.expression_pools=expression_pools
    def add(self, stage, **kwargs):
        row=StageTrace(self.context.trace_id,self.context.source_id,stage,**kwargs);self.rows.append(row);self.context.current_stage=stage;return row

    def source_and_normalization(self, source):
        values=[(k,v) for record in source.records for k,v in record.items() if not k.startswith("_")]
        ledger_by_field={x["field_name"]:x for x in source.provenance.get("normalization_fields",[])}
        types={k:_semantic(v,ledger_by_field.get(k,{}).get("semantic_type"),ledger_by_field.get(k,{}).get("normalization_reason")) for k,v in values}; counts=Counter(types.values())
        self.add("S0_SOURCE",outputs={"domain":source.domain,"language":source.language,"record_count":len(source.records),"field_names":list(dict.fromkeys(k for k,_ in values)),"field_count":len(values),"non_null_field_count":sum(v is not None for _,v in values),"field_types":types,"boolean_field_count":counts["boolean"],"numeric_field_count":counts["number"],"text_field_count":counts["short_text"],"long_text_field_count":counts["long_text"],"enum_field_count":counts["enum"]},metadata={"provenance":source.provenance,"information_metrics":[]})
        normalized=list(source.provenance.get("normalization_fields") or [])
        if not normalized:
            for field,value in values:
                normalized.append({"field_name":field,"raw_value":value,"normalized_value":value,"semantic_type":_semantic(value),"normalization_changed":False,"normalization_reason":"SOURCE_ADAPTER_OUTPUT_ALREADY_NORMALIZED"})
        for row in normalized:
            row["configured_type"]=row.get("semantic_type")
            row["semantic_type"]=_semantic(row.get("normalized_value"),row.get("configured_type"),row.get("normalization_reason"))
        self.add("S1_NORMALIZATION",input_refs=["S0_SOURCE"],outputs={"fields":normalized},metadata={"information_metrics":[]})

    def generation(self, source, document):
        available=list(dict.fromkeys(k for r in source.records for k in r if not k.startswith("_")))
        selected=list(dict.fromkeys(f.canonical_field for f in document.facts));omitted=[x for x in available if x not in selected]
        self.add("S2_FIELD_SELECTION",input_refs=["S1_NORMALIZATION"],outputs={"available_fields":available,"selected_fields":selected,"omitted_fields":omitted,"selected_count":len(selected),"omitted_count":len(omitted),"coverage_ratio":len(selected)/max(1,len(available))},metadata={"information_metrics":[]})
        generation_metadata=getattr(document,"generation_metadata",{}) or {}
        lexical=[];fep_guidance={x["field_name"]:x for x in generation_metadata.get("fep_guidance",[])}
        for f in document.facts:
            cue=fep_guidance.get(f.canonical_field)
            pool=self.expression_pools.get(f.canonical_field)
            expressions=(pool.get("expressions",[]) if isinstance(pool,dict) else getattr(pool,"expressions",[])) if pool else []
            pool_id=(pool.get("pool_id") if isinstance(pool,dict) else getattr(pool,"pool_id",None)) if pool else None
            observed_count=sum((x.get("source_type") if isinstance(x,dict) else x.source_type)=="observed" for x in expressions)
            generated_count=sum((x.get("source_type") if isinstance(x,dict) else x.source_type)=="llm_generated" for x in expressions)
            sampled=cue.get("sampled_expression") if cue else None;exact=bool(sampled and sampled.casefold() in document.canonical_text.casefold())
            lexical.append({"field_name":f.canonical_field,"source_semantic_value":f.value,"field_concept":cue.get("field_concept") if cue else None,"pool_version":cue.get("pool_version") if cue else None,"selector":cue.get("selector") if cue else None,"selected_mode":cue.get("selected_mode") if cue else "off","sampled_expression":sampled,"sampled_description":cue.get("sampled_description") if cue else None,"realized_expression":f.evidence,"realization_status":"EXACT" if exact else "NOT_EXACT" if sampled else "UNKNOWN","expression_pool_id":pool_id,"expression_pool_available":bool(pool),"pool_available":bool(pool),"candidate_count":cue.get("candidate_count") if cue else (len(expressions) if pool else 0),"observed_count":observed_count,"generated_count":generated_count,"candidate_expressions":None,"chosen_expression":None,"choice_probability":None,"probability":None,"surprisal":None,"metric_available":False,"unavailable_reason":"FEP_DETERMINISTIC_DIAGNOSTIC_NO_PROBABILITY" if cue else "POOL_AVAILABLE_BUT_NOT_YET_USED_FOR_GENERATION" if pool else "NO_EXPLICIT_EXPRESSION_POOL"})
        reason="POOL_AVAILABLE_BUT_NOT_YET_USED_FOR_GENERATION" if any(x["expression_pool_available"] for x in lexical) else "NO_EXPLICIT_EXPRESSION_POOL"
        unavailable=InformationMetric("lexicalization_entropy","S3_LEXICALIZATION",available=False,unavailable_reason=reason,estimation_method="not_estimated")
        self.add("S3_LEXICALIZATION",input_refs=["S2_FIELD_SELECTION"],outputs={"lexicalizations":lexical},metrics=[unavailable])
        sentences=[x.strip() for x in SENTENCES.split(document.canonical_text) if x.strip()] or [document.canonical_text]
        mapping=[];bound=0
        for index,sentence in enumerate(sentences):
            fields=[f.canonical_field for f in document.facts if f.evidence and f.evidence in sentence];bound+=len(fields);mapping.append({"sentence_id":index,"text":sentence,"fields":fields})
        per=[len(x["fields"]) for x in mapping];status="complete" if bound==len(document.facts) else "partial" if bound else "unavailable"
        self.add("S4_DISCOURSE",input_refs=["S3_LEXICALIZATION"],outputs={"sentences":mapping,"mapping_status":status,"sentence_count":len(sentences),"fact_count":len(document.facts),"facts_per_sentence":per,"single_fact_sentence_count":sum(x==1 for x in per),"multi_fact_sentence_count":sum(x>1 for x in per),"fusion_ratio":sum(x>1 for x in per)/max(1,len(per)),"field_order":[f.canonical_field for f in document.facts]},metadata={"information_metrics":[]})
        tokens=[x.casefold() for x in TOKENS.findall(document.canonical_text)]
        gate_meta=(generation_metadata or {}).get("entropy_gate")
        entropy_metrics=[]
        if gate_meta:
            entropy_metrics.append(InformationMetric("bag_entropy_gate","S5_SURFACE",available=True,value=gate_meta.get("fields"),estimation_method="bag_of_words_entropy",metadata={"rounds":gate_meta.get("rounds"),"triggered":gate_meta.get("triggered"),"p_max":gate_meta.get("p_max")}))
        self.add("S5_SURFACE",input_refs=["S4_DISCOURSE"],outputs={"canonical_text":document.canonical_text,"sentence_count":len(sentences),"token_count":len(tokens),"unique_token_count":len(set(tokens)),"average_sentence_length":len(tokens)/max(1,len(sentences)),"type_token_ratio":len(set(tokens))/max(1,len(tokens)),"repeated_bigram_ratio":_ngram_repeat(tokens,2),"repeated_trigram_ratio":_ngram_repeat(tokens,3)},metrics=entropy_metrics,metadata={"information_metrics":entropy_metrics,"metrics_are_descriptive_not_quality_gates":True})

    def binding(self, document, fact_rejections=None, blacklist_excluded=None):
        groups={status:[b for b in document.field_bindings if b.status==status] for status in ("SUPPORTED","OMITTED","CONFLICTED")}
        diagnoses=[]
        categories=Counter()
        for b in groups["CONFLICTED"]:
            category=_conflict_category(b);categories[category]+=1
            root="S1_NORMALIZATION" if b.reason in {"SOURCE_VALUE_MISMATCH","EVIDENCE_NOT_SUPPORTED"} else "S6_BINDING"
            diagnoses.append(TraceDiagnosis(category,"S6_BINDING",root,"WARNING",{"field":b.canonical_field,"evidence":b.evidence,"binder_reason":b.reason},root))
        self.add("S6_BINDING",input_refs=["S1_NORMALIZATION","S5_SURFACE"],outputs={"supported_fields":[b.canonical_field for b in groups["SUPPORTED"]],"omitted_fields":[b.canonical_field for b in groups["OMITTED"]],"conflicted_fields":[b.canonical_field for b in groups["CONFLICTED"]],"blacklist_excluded_fields":blacklist_excluded or [],"evidence_spans":[b.evidence for b in groups["SUPPORTED"]],"support_ratio":len(groups["SUPPORTED"])/max(1,len(document.field_bindings)),"conflict_reasons":dict(Counter(b.reason or "UNKNOWN" for b in groups["CONFLICTED"])),"classified_conflict_reasons":dict(categories),"field_bindings":[asdict(b) for b in document.field_bindings],"evidence_rejections":fact_rejections or []},status="WARNING" if groups["CONFLICTED"] else "INFO",anomalies=[d.anomaly_code for d in diagnoses],diagnosis=diagnoses,recommended_repair_stage=diagnoses[0].recommended_repair_stage if diagnoses else None,metadata={"information_metrics":[]})

    def judge(self, audit):
        judgment=(audit or {}).get("judgment") or {}; status=(audit or {}).get("status","NOT_RUN")
        repair=None; anomalies=[]
        if judgment.get("record_dump_detected"): repair="S4_DISCOURSE";anomalies.append("RECORD_DUMP")
        if judgment.get("naturalness_score",5)<=2 and not repair: repair="S5_SURFACE";anomalies.append("LOW_NATURALNESS")
        if len(judgment.get("unclear_field_bindings",[]))>1: repair="S4_DISCOURSE";anomalies.append("ROLE_AMBIGUITY")
        diagnoses=[TraceDiagnosis(code,"S7_JUDGE",repair or "S7_JUDGE","WARNING" if status!="FAIL" else "ERROR",{},repair) for code in anomalies]
        self.add("S7_JUDGE",input_refs=["S5_SURFACE","S6_BINDING"],outputs={"naturalness_score":judgment.get("naturalness_score"),"binding_clarity":judgment.get("binding_clarity_score"),"coherence":judgment.get("coherence_score"),"standalone_readability":judgment.get("standalone_interpretability_score"),"record_dump_detected":judgment.get("record_dump_detected"),"IE_training_suitability":judgment.get("ie_training_suitability_score"),"judge_status":status,"judge_reason":(audit or {}).get("reason"),"judgment":judgment},status=status,anomalies=anomalies,diagnosis=diagnoses,recommended_repair_stage=repair,metadata={"information_metrics":[]})

    def task_pair(self, pair, errors):
        task_id=pair.task_view_id
        self.add("S8_TASK",input_refs=["S6_BINDING","S7_JUDGE"],output_refs=[task_id],outputs={"task_id":task_id,"header_mode":pair.header_mode,"schema_fields":list(pair.surface_schema),"schema_size":len(pair.surface_schema),"instruction":pair.instruction,"instruction_pattern_id":pair.audit_metadata.get("instruction_variant"),"output_format":pair.output_format,"serializer_id":pair.serializer_id},metadata={"task_id":task_id,"information_metrics":[]})
        self.add("S9_PAIR",input_refs=[task_id],outputs={"trace_id":pair.trace_id,"source_id":pair.source_id,"group_id":pair.group_id,"task_id":task_id,"header_mode":pair.header_mode,"output_format":pair.output_format,"serializer_id":pair.serializer_id,"instruction":pair.instruction,"input_text":pair.canonical_text,"gold":pair.gold_answer,"pair_gate_status":"REJECTED" if errors else "ACCEPTED","rejection_reason":errors},status="FAIL" if errors else "PASS",anomalies=list(errors),recommended_repair_stage="S8_TASK" if errors else None,metadata={"task_id":task_id,"information_metrics":[]})

    def generation_failure(self, reason):
        for stage in ("S2_FIELD_SELECTION","S3_LEXICALIZATION","S4_DISCOURSE","S5_SURFACE","S6_BINDING","S7_JUDGE","S8_TASK"):
            self.add(stage,status="UNAVAILABLE",anomalies=[reason],recommended_repair_stage="S5_SURFACE",metadata={"not_executed_due_to":reason,"information_metrics":[]})
        self.add("S9_PAIR",status="FAIL",outputs={"pair_gate_status":"REJECTED","rejection_reason":[reason]},anomalies=[reason],recommended_repair_stage="S5_SURFACE")
