import json
import pytest

from reverseie.generation import LLMCompletion
from reverseie.core import GeneratedDocument, SourceItem
from reverseie.quality import NaturalnessJudge, parse_judgment


def judgment(status="PASS", **overrides):
    value={
        "overall_status":status,
        "naturalness_score":4,
        "binding_clarity_score":4,
        "coherence_score":4,
        "standalone_interpretability_score":4,
        "ie_training_suitability_score":4,
        "record_dump_detected":False,
        "schema_order_dependency_detected":False,
        "unlabeled_value_sequence_detected":False,
        "fragmentation_detected":False,
        "severe_template_artifact_detected":False,
        "unclear_field_bindings":[],
        "failure_reasons":[],
        "warning_reasons":[],
        "evidence_spans":[],
        "brief_rationale":"Coherent standalone passage.",
    }
    value.update(overrides)
    return value


class FakeLLM:
    def __init__(self, content, mode="live"):
        self.content=content;self.config={"mode":mode};self.error=None
    def complete(self, system, user):
        self.payload=json.loads(user)
        return LLMCompletion(self.content,"stop","",{},"r","m",1,1000)
    def record_parser_error(self, error): self.error=error


def test_warning_is_retained_for_review():
    llm=FakeLLM(json.dumps(judgment("WARNING")))
    result=NaturalnessJudge({"enabled":True},llm).evaluate(SourceItem("s","medical","en",[]),GeneratedDocument("s","A coherent passage.",[]),{"hard_errors":[],"warnings":["TEXT_TOO_SHORT"]})
    assert result["status"]=="WARNING"
    assert result["deterministic_warnings"]==["TEXT_TOO_SHORT"]


def test_objective_signals_force_fail_and_bad_schema_fails_closed():
    parsed,status=parse_judgment(json.dumps(judgment("PASS",unlabeled_value_sequence_detected=True)))
    assert status=="PARSED" and parsed["overall_status"]=="FAIL"
    llm=FakeLLM("{}")
    result=NaturalnessJudge({"enabled":True},llm).evaluate(SourceItem("s","x","en",[]),GeneratedDocument("s","Text.",[]),{"hard_errors":[],"warnings":[]})
    assert result["status"]=="FAIL"
    assert llm.error=="NATURALNESS_JUDGE_SCHEMA_KEYS_INVALID"


def test_record_dump_alone_is_review_warning_not_hard_fail():
    parsed,status=parse_judgment(json.dumps(judgment("FAIL",record_dump_detected=True,naturalness_score=2)))
    assert status=="PARSED" and parsed["overall_status"]=="WARNING"


def test_mock_mode_skips_subjective_judgment():
    llm=FakeLLM("",mode="mock")
    result=NaturalnessJudge({"enabled":True},llm).evaluate(SourceItem("s","x","en",[]),GeneratedDocument("s","Text.",[]),{"hard_errors":[],"warnings":["TEXT_TOO_SHORT"]})
    assert result["status"]=="SKIPPED"


class SequenceLLM(FakeLLM):
    def __init__(self, responses):
        super().__init__("")
        self.responses = iter(responses)
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        self.content = json.dumps(next(self.responses))
        return super().complete(system, user)


def evaluate_sequence(responses):
    llm = SequenceLLM(responses)
    judge = NaturalnessJudge({"enabled": True}, llm)
    result = judge.evaluate(SourceItem("s", "x", "en", []), GeneratedDocument("s", "Text.", []), {"warnings": []})
    return result, judge, llm


@pytest.mark.parametrize("score", [4, 5])
def test_consistent_pass_unchanged_even_with_cautious_reason(score):
    result, judge, llm = evaluate_sequence([judgment(binding_clarity_score=score,
        brief_rationale="$100 may correspond to payment_usd or payment_gbp; possibly ambiguous and unclear.")])
    assert result["status"] == "PASS"
    assert llm.calls == 1
    assert not any(judge.metrics.values())


@pytest.mark.parametrize("score,status", [(5, "PASS"), (5, "WARNING"), (4, "PASS")])
def test_structural_inconsistency_recovers(score, status):
    result, judge, llm = evaluate_sequence([
        judgment(status, binding_clarity_score=score, unclear_field_bindings=["payment_usd/payment_gbp"]),
        judgment(binding_clarity_score=4),
    ])
    assert result["status"] == "PASS"
    assert llm.calls == 2
    assert "consistency_reminder" in llm.payload
    assert judge.metrics == dict(judge_consistency_failures=1, judge_consistency_retries=1,
                                 judge_consistency_recovered=1, judge_consistency_unresolved=0)


@pytest.mark.parametrize("second", [judgment(binding_clarity_score=5, unclear_field_bindings=["x"]), {}])
def test_unresolved_consistency_is_review_not_rejection(second):
    result, judge, llm = evaluate_sequence([
        judgment(binding_clarity_score=5, unclear_field_bindings=["x"]), second])
    assert result["status"] == "WARNING"
    assert result["reason"] == "JUDGE_OUTPUT_INCONSISTENT"
    assert result["review_required"]
    assert result["judgment"] is None
    assert judge.metrics["judge_consistency_unresolved"] == 1
    assert llm.calls == 2


def test_pipeline_preserves_review_without_rejecting():
    from types import SimpleNamespace
    from reverseie.pipeline import evaluate_naturalness, PipelineState
    llm = SequenceLLM([judgment(binding_clarity_score=5, unclear_field_bindings=["x"])] * 2)
    seen = []
    trace = SimpleNamespace(context=None, judge=seen.append)
    state = PipelineState()
    document, failed = evaluate_naturalness(
        SourceItem("s", "x", "en", []), GeneratedDocument("s", "Text.", []),
        {"warnings": []}, trace, {}, SimpleNamespace(naturalness=NaturalnessJudge({"enabled": True}, llm)), state)
    assert not failed and not state.rejected
    assert document.quality_audit["naturalness_judge"]["review_required"]
    assert seen[0]["status"] == "WARNING"
