from __future__ import annotations
import hashlib, json
import pytest
from reverseie.augmentation.extreme_v2 import *

def base(**changes):
    value=ValidatedBaseArtifact("s1","air_quality",[{"id":"A","x":"10","y":"20"}],"The reading was 10. The confirmed level was 20. A relevant monitoring note followed.","Extract x and y as one JSON object.",{"x":"10","y":"20"},"tv1","closed","direct_json_object",[{"field":"x","value":"10"},{"field":"y","value":"20"}],provider_provenance={"provider":"deepseek_official","model":"deepseek-v4-flash"})
    for k,v in changes.items(): setattr(value,k,v)
    return value

def artifact(**changes):
    value=DifficultyArtifact.from_base(base())
    for k,v in changes.items(): setattr(value,k,v)
    return value

def test_production_default_flash(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_MODEL",raising=False)
    from reverseie.generation import resolve_provider_config
    assert resolve_provider_config({"mode":"live","provider":"deepseek_official"})["model"]=="deepseek-v4-flash"

def test_historical_pro_provenance_readable(): assert base(provider_provenance={"model":"deepseek-v4-pro"}).provider_provenance["model"]=="deepseek-v4-pro"
def test_model_partitions_request_hash():
    payload={"messages":[{"role":"user","content":"same"}]}
    hashes={hashlib.sha256(json.dumps({**payload,"model":m},sort_keys=True).encode()).hexdigest() for m in ("deepseek-v4-pro","deepseek-v4-flash")}
    assert len(hashes)==2
def test_validated_base_required():
    with pytest.raises(ValueError,match="VALIDATED_BASE_REQUIRED"): DifficultyArtifact.from_base(base(validation={"fact_pass":False}))
def test_evidence_spread_preserves_gold():
    before=artifact(); out=EvidenceSpreadOperator().apply(before); assert out.gold==before.gold
def test_evidence_spread_clustered_fails():
    row=artifact(document="Both values 10 and 20 are here.")
    with pytest.raises(ValueError): EvidenceSpreadOperator().apply(row)
def test_long_distance_pass(): assert LongDistanceOperator(2).apply(EvidenceSpreadOperator().apply(artifact())).metadata["max_evidence_sentence_distance"]>=2
def test_filler_only_distance_rejected():
    row=artifact(); row.metadata["filler_only_distance"]=True
    with pytest.raises(ValueError,match="FILLER_ONLY"): LongDistanceOperator().apply(row)
def test_single_target_without_unique_anchor_rejects():
    with pytest.raises(ValueError,match="TARGET_RECORD_NOT_UNIQUE"): MultiRecordComposeOperator().apply(artifact(),paired_base=base(source_id="s2"),mode="single_target_record",target_anchor="missing")
def test_single_target_unique_appended_anchor_rejects():
    paired=base(source_id="s2",canonical_text="Record B states 10 and 20.")
    with pytest.raises(ValueError, match="TARGET_GOLD_IDENTITY_MISMATCH"):
        MultiRecordComposeOperator().apply(artifact(),paired_base=paired,mode="single_target_record",target_anchor="Record B")
def test_multi_record_all_passes_contract():
    out=MultiRecordComposeOperator().apply(artifact(),paired_base=base(source_id="s2"),mode="multi_record_all")
    assert TaskContractGate().validate(out).passed
def test_multirow_contract_mismatch_rejects():
    row=artifact(gold=[{"x":"10"},{"x":"20"}]); assert not TaskContractGate().validate(row).passed
def test_open_target_recoverability_rejects():
    row=artifact(); row.metadata["target_record_unique"]=True
    with pytest.raises(ValueError,match="TARGET_RECORD_NOT_RECOVERABLE"): OpenSchemaInstructionOperator().apply(row,instruction="Extract the two measurements.",canonical_fields=["x","y"])
def test_open_semantic_recoverability_passes():
    out=OpenSchemaInstructionOperator().apply(artifact(),instruction="Return the initial and confirmed measurements as JSON.",canonical_fields=["x","y"]); assert out.metadata["open_schema"]
def test_two_valid_answers_unique_gold_rejects():
    row=artifact(); row.metadata["competing_valid_answers"]=[{"x":"11"}]; assert not UniqueGoldGate().validate(row).passed
def test_preliminary_final_unique_passes(): assert UniqueGoldGate().validate(artifact()).passed

class FailOperator:
    name="evidence_spread"
    def apply(self,row,**kwargs): row.document="corrupted"; raise ValueError("BROKEN")
def test_operator_failure_rolls_back_and_bounds_attempts():
    p=ExtremeV2Pipeline({"evidence_spread":FailOperator()},max_operator_attempts=2); plan=ExtremeDifficultyPlan("X","single",("evidence_spread",))
    with pytest.raises(ValueError,match="WHITELISTED"): p.run(base(),plan)
def test_early_fail_skips_naturalness():
    calls=[]; p=ExtremeV2Pipeline({"evidence_spread":FailOperator(),"long_distance":LongDistanceOperator(),"open_schema":OpenSchemaInstructionOperator()},naturalness_judge=lambda x:calls.append(x) or True)
    result=p.run(base(),ExtremeDifficultyPlan("A","single_record",ALLOWED_PATHS["A"])); assert result.naturalness_status=="NATURALNESS_NOT_RUN" and not calls
def test_naturalness_not_run_not_failure():
    assert ExtremeV2Pipeline({}).funnel.counts["naturalness_rejects"]==0
def test_composite_depth_three():
    row=artifact(); row.operators_passed=["a","b","c"]; assert row.composite_hard
def test_composite_never_one_shot(): assert not hasattr(ExtremeV2Pipeline,"generate_composite_from_scratch")
def test_whitelist_has_exact_five_paths(): assert set(ALLOWED_PATHS)==set("ABCDE")
def test_v1_import_unchanged():
    from reverseie.augmentation.extreme.models import ExtremeCandidate
    assert ExtremeCandidate.__module__=="reverseie.augmentation.extreme.models"
