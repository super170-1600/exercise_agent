from __future__ import annotations

import pytest

from reverseie.complexity.candidate_ambiguity import score_external_candidate_result


def payload(gold,wrong,extra=None):
    rows=[{"value":"gold","role":"gold","token_logprobs":gold},{"value":"wrong","role":"competitor","token_logprobs":wrong}]
    if extra is not None:rows.append({"value":"other","role":"competitor","token_logprobs":extra})
    return {"sample_id":"s","target":"issue_date","probe_model":"M0-Llama-Stage2","candidates":rows}


def test_gold_dominant_has_positive_margin_and_low_entropy():
    r=score_external_candidate_result(payload([-0.1,-0.1],[-10,-10]));assert r.status=="complete" and r.gold_probability>r.strongest_competitor_probability and r.gold_margin>0 and r.normalized_candidate_entropy<.01


def test_equal_means_give_half_zero_margin_and_unit_entropy():
    r=score_external_candidate_result(payload([-1,-1],[-1,-1]));assert r.gold_probability==pytest.approx(.5) and r.strongest_competitor_probability==pytest.approx(.5) and r.gold_margin==pytest.approx(0) and r.normalized_candidate_entropy==pytest.approx(1)


def test_wrong_dominant_negative_margin_and_hard_negative():
    r=score_external_candidate_result(payload([-3,-3],[-1,-1]));assert r.gold_margin<0 and r.strongest_competitor=="wrong" and r.misleading


def test_three_candidate_entropy_is_normalized():
    r=score_external_candidate_result(payload([-1],[-2],[-3]));assert 0<=r.normalized_candidate_entropy<=1


def test_length_normalization_removes_accumulation_bias():
    r=score_external_candidate_result(payload([-1]*4,[-1]*8));assert r.candidate_scores[0].sum_logprob==-4 and r.candidate_scores[1].sum_logprob==-8 and r.candidate_scores[0].mean_logprob==r.candidate_scores[1].mean_logprob and r.gold_probability==pytest.approx(.5)


def test_empty_tokens_are_incomplete():assert score_external_candidate_result(payload([],[-1])).status=="incomplete"
def test_missing_gold_is_invalid():
    p=payload([-1],[-2]);p["candidates"][0]["role"]="competitor";assert score_external_candidate_result(p).status=="invalid"
def test_one_candidate_is_unavailable():assert score_external_candidate_result({"candidates":[{"value":"x","role":"gold","token_logprobs":[-1]}]}).status=="unavailable"
@pytest.mark.parametrize("bad",[float("nan"),float("inf"),-float("inf")])
def test_nonfinite_is_invalid(bad):assert score_external_candidate_result(payload([bad],[-1])).status=="invalid"
