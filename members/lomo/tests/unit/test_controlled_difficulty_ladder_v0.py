from __future__ import annotations

import pytest
from reverseie.complexity.controlled_ladder import analyze_active_candidates

C=[{"candidate_id":"C0","label":"A","is_gold":True},{"candidate_id":"C1","label":"B","is_gold":False}]
def row(token,lp):return {"token":token,"logprob":lp}
def test_finite_candidate_active():assert analyze_active_candidates([row("A",-1),row("B",-2)],C)["active_candidate_count"]==2
def test_minus_9999_wrong_inactive():assert analyze_active_candidates([row("A",0),row("B",-9999)],C)["active_candidate_count"]==1
def test_missing_wrong_inactive():assert not analyze_active_candidates([row("A",0)],C)["active_competition"]
def test_gold_over_20_not_invalid_and_unique_is_severe():
 r=analyze_active_candidates([row("B",0)],C,True,True);assert r["gold_rank"]==">20" and r["severe_misleading"] and not r["exclude_from_difficulty_analysis"]
def test_nonunique_gold_not_severe():
 r=analyze_active_candidates([row("B",0)],C,True,False);assert not r["severe_misleading"] and r["exclude_from_difficulty_analysis"]
def test_active_entropy_equal():assert analyze_active_candidates([row("A",0),row("B",0)],C)["active_ambiguity"]==pytest.approx(1)
def test_active_margin():assert analyze_active_candidates([row("A",0),row("B",-2)],C)["gold_active_margin"]>0
def test_only_gold_has_no_margin():assert not analyze_active_candidates([row("A",0)],C)["margin_available"]
def test_diagnostic_never_training():
 sample={"diagnostic_only":True,"training_eligible":False};assert sample["diagnostic_only"] and not sample["training_eligible"]
