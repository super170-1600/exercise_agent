from __future__ import annotations

from copy import deepcopy

from reverseie.complexity import DependencyToken, DualViewComplexityScorer, ParsedDocument


def doc(text, specs):
    tokens=[]; cursor=0
    for index,(word,head,dep,sentence) in enumerate(specs):
        start=text.index(word,cursor); tokens.append(DependencyToken(index,word,start,start+len(word),head,dep,sentence)); cursor=start+len(word)
    return ParsedDocument(text,tuple(tokens))


SIMPLE="John works."
COMPLEX="Microsoft, which John joined after leaving a startup, employs him."
SIMPLE_DOC=doc(SIMPLE,[("John",0,"ROOT",0),("works",1,"ROOT",0),(".",2,"ROOT",0)])
COMPLEX_DOC=doc(COMPLEX,[("Microsoft",7,"nsubj",0),("which",3,"obj",0),("John",3,"nsubj",0),("joined",0,"acl:relcl",0),("after",3,"prep",0),("leaving",4,"advcl",0),("startup",5,"obj",0),("employs",7,"ROOT",0),("him",7,"obj",0),(".",7,"punct",0)])


class Parser:
    def parse(self,text): return {SIMPLE:SIMPLE_DOC,COMPLEX:COMPLEX_DOC}[text]


def test_simple_sentence_has_lower_global_score():
    scorer=DualViewComplexityScorer(Parser())
    assert scorer.score_global(SIMPLE)["score"] < scorer.score_global(COMPLEX)["score"]


def test_nested_structure_changes_global_components():
    scorer=DualViewComplexityScorer(Parser()); simple=scorer.score_global(SIMPLE); complex_=scorer.score_global(COMPLEX)
    assert complex_["complex_clause_count"] > simple["complex_clause_count"]
    assert complex_["tree_depth_max_raw"] > simple["tree_depth_max_raw"]
    assert complex_["dependency_distance_mean"] > simple["dependency_distance_mean"]


def test_same_text_different_target_has_same_global_score():
    scorer=DualViewComplexityScorer(Parser())
    assert scorer.profile(COMPLEX,.2,True)["global"] == scorer.profile(COMPLEX,.8,True)["global"]


def test_same_text_different_target_can_have_different_target_score():
    scorer=DualViewComplexityScorer(Parser())
    assert scorer.profile(COMPLEX,.2,True)["target"]["score"] != scorer.profile(COMPLEX,.8,True)["target"]["score"]


def test_gold_span_unavailable_keeps_global_but_not_target():
    profile=DualViewComplexityScorer(Parser()).profile(COMPLEX,.8,False)
    assert profile["global"]["available"] and not profile["target"]["available"] and profile["target"]["score"] is None


def test_adding_profile_does_not_modify_existing_tsc_or_fed_metadata():
    candidate={"tsc":{"score_mean":.7},"field_extraction_difficulty":{"score":.5}}
    before=deepcopy(candidate); candidate["dual_view_structural_complexity"]=DualViewComplexityScorer(Parser()).profile(SIMPLE,.7,True)
    assert candidate["tsc"]==before["tsc"] and candidate["field_extraction_difficulty"]==before["field_extraction_difficulty"]
