import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from reverseie.augmentation.expression_pool import ExpressionCandidate,ExpressionPool,ExperimentDataPolicy,ObservedExpressionMiner,load_clean_pools,validate_expression_pool_for_training
from reverseie.augmentation.expression_pool.audit_integrity import validate_provider_audit_integrity
from reverseie.augmentation.expression_pool.models import SemanticJudgment
from reverseie.generation.llm_client import LLMClient
from reverseie.trace.core import TraceContext
from reverseie.trace.reconstruct import TraceBuilder

ROOT=Path(__file__).parents[2]
def accepted(source="observed"):
    return ExpressionCandidate("authors","author list",source,dataset_split="train",benchmark_role="TRAINING_SOURCE",eligible_for_training=True,eligibility_reason="ALLOWED_TRAINING_LINEAGE",status="ACCEPTED",expression_id="x1",ancestor_expression_ids=["seed"] if source=="llm_generated" else [],ancestor_benchmark_roles=["TRAINING_SOURCE"] if source=="llm_generated" else [],ancestor_dataset_splits=["train"] if source=="llm_generated" else [],semantic_judge=SemanticJudgment("authors","author list","PASS","EQUIVALENT","same"))

def test_test_split_observed_seed_forbidden():
    with pytest.raises(ValueError,match="TEST_SPLIT_FORBIDDEN"):
        ObservedExpressionMiner([]).mine_files([(Path("not-read.json"),"test")])

def test_held_out_expression_is_ineligible():
    x=ExpressionCandidate("x","x","observed",dataset_split="test");ExperimentDataPolicy().apply(x)
    assert not x.eligible_for_training and x.benchmark_role=="HELD_OUT_TEST"

def test_generated_with_test_ancestor_is_forbidden():
    parent=ExpressionCandidate("x","x","observed",dataset_split="test");ExperimentDataPolicy().apply(parent)
    child=ExpressionCandidate("x","alias","llm_generated");ExperimentDataPolicy().apply(child,[parent])
    assert not child.eligible_for_training and child.eligibility_reason=="DERIVED_FROM_HELD_OUT_TEST"

def test_train_only_expression_can_enter_pool():
    x=accepted();assert validate_expression_pool_for_training({"authors":ExpressionPool("authors",[],"text","p",[x])})

def test_clean_pool_has_zero_test_provenance(clean_pool):
    pools=load_clean_pools(clean_pool)
    assert sum(x.benchmark_role=="HELD_OUT_TEST" for p in pools.values() for x in p.expressions)==0

def test_clean_pool_has_zero_forbidden_ancestor(clean_pool):
    pools=load_clean_pools(clean_pool)
    assert all(x.eligibility_reason!="DERIVED_FROM_HELD_OUT_TEST" for p in pools.values() for x in p.expressions)

def test_provider_audit_restart_does_not_overwrite(tmp_path):
    cfg={"model":"m","audit_dir":str(tmp_path)}
    for _ in range(2):
        c=LLMClient(cfg);c.calls=1;c._audit(1,"h",10,"{}",{"id":"r","choices":[{"message":{"content":"{}"}}]},None,None,"system","user")
    assert len(list(tmp_path.glob("call_*.json")))==2

def test_unjudged_candidate_is_rejected_by_validator():
    x=accepted();x.status="UNJUDGED";x.eligible_for_training=False
    with pytest.raises(ValueError):validate_expression_pool_for_training({"authors":ExpressionPool("authors",[],"text","p",[x])})

def test_s3_defaults_to_clean_pool(clean_pool):
    b=TraceBuilder(TraceContext("t","s","d","en"));source=SimpleNamespace(records=[{"authors":"Ada"}]);fact=SimpleNamespace(canonical_field="authors",value="Ada",evidence="Ada")
    b.generation(source,SimpleNamespace(facts=[fact],canonical_text="Ada."));row=next(x for x in b.rows if x.stage=="S3_LEXICALIZATION").outputs["lexicalizations"][0]
    assert row["pool_available"] and row["chosen_expression"] is None and row["probability"] is None

def test_clean_pool_validation(clean_pool):
    assert validate_expression_pool_for_training(load_clean_pools(clean_pool))


@pytest.fixture
def clean_pool(tmp_path, monkeypatch):
    """Synthetic contract fixture; does not certify the local research pool."""
    path = tmp_path / "data/generated/expression_pools/current/expression_pools.json"
    path.parent.mkdir(parents=True)
    pool = ExpressionPool("authors", [], "text", "test-pool", [accepted()])
    path.write_text(json.dumps({
        "build_metadata": {"pool_version": "v1-clean", "held_out_test_used": False},
        "pools": {"authors": pool.to_dict()},
    }), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return path
