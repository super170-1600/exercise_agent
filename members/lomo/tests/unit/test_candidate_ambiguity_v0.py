from __future__ import annotations

import json
import math
import pytest

from reverseie.complexity.candidate_ambiguity import CandidatePool,compute_candidate_ambiguity,is_valid_logprob,label_logprobs,normalize_label,normalize_logprobs
from reverseie.complexity.candidate_proposal import parse_proposal


def pool(n=2,gold="F0"):
    return CandidatePool("F0",gold,[f"F{i}" for i in range(n)],[str(i) for i in range(n)])


def test_k1_is_unavailable(): assert not compute_candidate_ambiguity(pool(1),[0])[0].available
def test_equal_probability_entropy_one_and_sum_one():
    result,scores=compute_candidate_ambiguity(pool(3),[0,0,0]); assert result.candidate_ambiguity==pytest.approx(1); assert sum(x.probability for x in scores)==pytest.approx(1)
def test_dominant_entropy_low_and_gold_margin_positive():
    result,_=compute_candidate_ambiguity(pool(3),[0,-20,-20]); assert result.candidate_ambiguity<.01 and result.gold_margin>0
def test_wrong_candidate_dominant_margin_negative(): assert compute_candidate_ambiguity(pool(2),[-10,0])[0].gold_margin<0
def test_stable_logsumexp(): assert normalize_logprobs([10000,9999])==pytest.approx([.7310585786,.2689414214])
def test_hallucinated_field_rejected():
    with pytest.raises(ValueError,match="HALLUCINATED"): parse_proposal('{"targets":[{"target_field_id":"F0","competitor_field_ids":["F9"]}]}',{"F0","F1"},{"F0":"F0"})
def test_gold_cannot_be_competitor():
    with pytest.raises(ValueError,match="GOLD_AS_COMPETITOR"): parse_proposal('{"targets":[{"target_field_id":"F0","competitor_field_ids":["F0"]}]}',{"F0","F1"},{"F0":"F0"})
def test_missing_label_unavailable(): assert label_logprobs([{"token":" A","logprob":-1}],list("AB"))[1]=="candidate_label_missing_from_top_logprobs"
def test_minus_9999_sentinel_is_missing(): assert label_logprobs([{"token":"A","logprob":0},{"token":"B","logprob":-9999}],list("AB"))[0] is None
@pytest.mark.parametrize("value",[-9999,None,float("nan")])
def test_invalid_logprob_values(value): assert not is_valid_logprob(value)
def test_finite_negative_logprob_is_valid(): assert is_valid_logprob(-12.5)
def test_numeric_and_xyz_labels_normalize(): assert normalize_label(" 2")=="2" and normalize_label("\nX")=="X"
@pytest.mark.parametrize("raw",["A"," A","\nA"])
def test_label_whitespace_normalization(raw): assert normalize_label(raw)=="A"
def test_no_synthetic_field_can_enter_proposal():
    with pytest.raises(ValueError): parse_proposal('{"targets":[{"target_field_id":"F0","competitor_field_ids":["synthetic"]}]}',{"F0"},{"F0":"F0"})




def test_self_report_competition_does_not_determine_k():
    proposal=parse_proposal('{"F0":[]}',{"F0","F1"},{"F0":"F0"})[0]
    assert "candidate_competition" and not proposal.competitor_field_ids
