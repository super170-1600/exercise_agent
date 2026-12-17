from __future__ import annotations

import pytest

from reverseie.complexity import score_direct_cue_from_spans, score_record_aware_distractor
from reverseie.complexity import DependencyToken, ParsedDocument, TSCScorer
from reverseie.core import CanonicalSample
from reverseie.augmentation.operators import placeholderize_record, restore_placeholders, validate_placeholders


def test_placeholder_restore_produces_exact_gold_span():
    text, mapping = placeholderize_record([{"patient_name": "Daniel Moore"}])
    restored, spans = restore_placeholders(text, mapping)
    span = spans[0]
    assert span["placeholder"] == "[[R0_F0]]"
    assert restored[span["span_start"]:span["span_end"]] == "Daniel Moore"


def test_word_bag_surface_does_not_change_gold_identity():
    text, mapping = placeholderize_record([{"patient_name": "Daniel Moore"}], {"patient_name": "individual"})
    restored, spans = restore_placeholders(text, mapping)
    assert "individual Daniel Moore" in restored
    assert spans[0]["field"] == "patient_name" and spans[0]["surface_lineage"]["surface_source"] == "word_bag"


def test_llm_style_wrapper_restores_span_exactly():
    _, mapping = placeholderize_record([{"patient_name": "Daniel Moore"}], {"patient_name": "individual"})
    restored, spans = restore_placeholders("the individual identified as [[R0_F0]]", mapping)
    assert restored[spans[0]["span_start"]:spans[0]["span_end"]] == "Daniel Moore"


def test_missing_placeholder_is_rejected():
    _, mapping = placeholderize_record([{"patient_name": "Daniel Moore"}])
    assert not validate_placeholders("patient missing", mapping)["passed"]
    with pytest.raises(ValueError): restore_placeholders("patient missing", mapping)


def test_modified_placeholder_is_rejected():
    _, mapping = placeholderize_record([{"patient_name": "Daniel Moore"}])
    assert not validate_placeholders("patient [[R0_F9]]", mapping)["passed"]


def _span(record, field, value, start=0, surface=None):
    return {"record_index": record, "record_key": None, "field": field, "value": value, "span_start": start, "span_end": start+len(value), "gold_span_available": True, "span_source": "native_placeholder", "surface_lineage": {"canonical_field": field, "selected_surface": surface or field.replace("_", " "), "surface_source": "canonical_normalization"}}


def test_cross_record_gold_dates_are_not_distractors():
    result = score_record_aware_distractor([_span(0,"visit_date","2025-06-02"), _span(1,"visit_date","2021-12-13")])
    assert result["score"] == 0 and all(row["distractor_count"] == 0 for row in result["targets"])


def test_same_record_date_is_a_distractor():
    result = score_record_aware_distractor([_span(0,"visit_date","2025-06-02"), _span(0,"birth_date","1999-03-17")])
    assert result["score"] == 1 and result["targets"][0]["distractors"][0]["value"] == "1999-03-17"


def test_direct_cue_uses_gold_span_and_surface_lineage():
    text = "The balance amount was 43251.76 GBP."
    start = text.index("43251.76 GBP")
    result = score_direct_cue_from_spans(text, [_span(0,"balance_amount","43251.76 GBP",start,"balance amount")])
    assert result["available"] and result["score"] == 1


def test_unrecoverable_surface_makes_direct_cue_unavailable():
    text = "The individual identified as Daniel Moore arrived."
    start = text.index("Daniel Moore")
    result = score_direct_cue_from_spans(text, [_span(0,"patient_name","Daniel Moore",start,"patient")])
    assert result["available"] is False and result["score"] is None


def test_tsc_localization_prefers_explicit_gold_span():
    text = "Microsoft and Microsoft"
    tokens = (DependencyToken(0,"Microsoft",0,9,1,"nsubj",0), DependencyToken(1,"and",10,13,1,"ROOT",0), DependencyToken(2,"Microsoft",14,23,1,"conj",0))
    class Parser:
        def parse(self, value): return ParsedDocument(value, tokens)
    config = {"version":"tsc_v1","dependency_radius":2,"depth_cap":5,"distance_cap":8,"clause_cap":3,"weights":{"dependency_entropy":.25,"dependency_depth":.25,"target_distance":.25,"clause_complexity":.25}}
    span = _span(0,"company","Microsoft",14,"company")
    sample = CanonicalSample("x","ondemand",text,"Extract",{"rows":[{"company":"Microsoft"}]},metadata={"gold_spans":[span]})
    result = TSCScorer(Parser(),config).score(sample).metadata["syntactic_complexity"]
    assert result["targets"][0]["span"] == [14,23]
    assert result["targets"][0]["localization_source"] == "native_placeholder"
