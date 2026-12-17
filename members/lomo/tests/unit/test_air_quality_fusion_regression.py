"""Minimal factual-binding regression for the validated air-quality A/B/C sample."""
import json
from types import SimpleNamespace

import pytest

from reverseie.augmentation.fusion import LLMFusion, build_context
from reverseie.core import TaskPair
from reverseie.quality.naturalness_judge import BOOLS, LISTS, SCORES


ROWS = [
    {"_record_key": "2", "measurement_date": "10/03/2004",
     "benzene": "11,9", "measurement_time": "18.00.00"},
    {"_record_key": "3", "measurement_date": "10/03/2004",
     "benzene": "9,4", "measurement_time": "19.00.00"},
    {"_record_key": "4", "measurement_date": "10/03/2004",
     "benzene": "9,0", "measurement_time": "20.00.00"},
]


def air_fixture():
    pair = TaskPair(
        task_view_id="tv_d51f92c0806afc241fd7dd39",
        group_id="grp_e0f38f2f4211645d76186295",
        source_id="src_5ffcb2d7e5a8f3ebac267d6fa4e25c24",
        domain="air_quality", language="en", instruction_language="en",
        canonical_text="At 18.00.00 on 10/03/2004, benzene was 11,9.",
        header_type="fixed_header",
        selected_canonical_fields=["measurement_date", "benzene"],
        surface_schema={"measurement_date": "measurement_date", "benzene": "benzene"},
        instruction=("Return only measurement_date, benzene from the passage, formatted as a JSON "
                     "object with columns and rows. Extract only the record where "
                     'measurement_time = "18.00.00".'),
        serializer="columns_rows_json",
        gold_answer={"columns": ["measurement_date", "benzene"],
                     "rows": [{"measurement_date": "10/03/2004", "benzene": "11,9"}]},
        gold_lineage=[
            {"record_key": "2", "canonical_field": "measurement_date",
             "surface_field": "measurement_date", "value": "10/03/2004",
             "evidence": "10/03/2004"},
            {"record_key": "2", "canonical_field": "benzene",
             "surface_field": "benzene", "value": "11,9", "evidence": "11,9"},
        ],
        pair_gate_status="ACCEPTED",
        audit_metadata={
            "pair_type": "single_target",
            "task_spec": {
                "task_type": "single_target", "target_records": ["2"],
                "target_selector": {"measurement_time": "18.00.00"},
                "target_fields": ["measurement_date", "benzene"],
                "extraction_scope": "target",
                "output_format": {"serializer": "columns_rows_json",
                                  "schema": {"measurement_date": "measurement_date",
                                             "benzene": "benzene"}},
            },
        },
    )
    context = build_context(
        pair, ROWS, {"2": ROWS[0]},
        selected_fields=("measurement_date", "benzene", "measurement_time"),
        scenario="row_competition", entity_fields=("measurement_time",),
        random_seed=20260917,
    )
    return pair, context


def naturalness_pass():
    return {
        "overall_status": "PASS", **dict.fromkeys(SCORES, 5),
        **dict.fromkeys(BOOLS, False), **{key: [] for key in LISTS},
        "brief_rationale": "The readings are clear and naturally connected.",
    }


class AirQualityLLM:
    config = {"mode": "live"}

    def __init__(self, defect=None):
        self.defect = defect
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        payload = json.loads(user)
        if self.calls == 1:
            entries = payload["records"]
            benzenes = [entry["benzene"] for entry in entries]
            if self.defect == "swapped_values":
                benzenes = benzenes[1:] + benzenes[:1]
            sentences = [
                (f"At {entry['measurement_time']} on {entry['measurement_date']}, "
                 f"the benzene reading was {benzene}.")
                for entry, benzene in zip(entries, benzenes)
            ]
            text = " ".join(reversed(sentences))
            assigned = sentences[1:] + sentences[:1] if self.defect == "wrong_evidence_owner" else sentences
            evidence = [[sentence] for sentence in assigned]
            return SimpleNamespace(content=json.dumps(
                {"text": text, "record_evidence": evidence}))
        if self.calls == 2:
            return SimpleNamespace(content='{"status":"PASS","issues":[]}')
        return SimpleNamespace(content=json.dumps(naturalness_pass()))

    def record_parser_error(self, message):
        raise AssertionError(message)


def test_air_quality_harmless_narrative_reordering_passes_full_checks():
    pair, context = air_fixture()
    llm = AirQualityLLM()
    fused = LLMFusion(
        llm, random_seed=20260917, rendering_mode="discourse_fusion").fuse(pair, context)

    audit = fused.audit_metadata["fusion"]
    assert "FIRST_MENTION_ORDER_CHANGED" in audit["warnings"]
    assert audit["fact_review"] == {"status": "PASS", "issues": []}
    assert audit["naturalness"]["status"] == "PASS"
    assert fused.gold_answer == pair.gold_answer
    assert fused.gold_lineage == pair.gold_lineage
    assert fused.instruction == pair.instruction


@pytest.mark.parametrize("defect", ["swapped_values", "wrong_evidence_owner"])
def test_air_quality_rejects_value_swap_or_wrong_evidence_owner(defect):
    pair, context = air_fixture()
    llm = AirQualityLLM(defect)
    with pytest.raises(ValueError, match="FUSION_LLM_FIELD_EVIDENCE_MISSING"):
        LLMFusion(
            llm, random_seed=20260917, rendering_mode="discourse_fusion").fuse(pair, context)
    assert llm.calls == 1  # deterministic binding gate rejects before LLM review
