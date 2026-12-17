from copy import deepcopy
import pytest
from reverseie.augmentation.extreme_v2 import (
    ValidatedBaseArtifact, DifficultyArtifact, MultiRecordComposeOperator,
    UniqueGoldGate, TaskContractGate,
)


def base(name, code):
    record = {"_record_key": name, "name": name, "tracking_code": code}
    return ValidatedBaseArtifact(name, "shipping", [record], f"{name} has tracking code {code}.",
        "Return the tracking code as JSON.", {"tracking_code": code}, name, "closed",
        "direct_json_object", [{"record_key": name, "canonical_field": "tracking_code",
        "value": code, "evidence": code}], provider_provenance={"source": name})


def compose(a, b, anchor):
    return MultiRecordComposeOperator().apply(a, paired_base=b, mode="single_target_record", target_anchor=anchor)


@pytest.mark.parametrize("target,context", [("Bob", "Cara"), ("Cara", "Bob")])
def test_select_whole_base_preserves_unit(target, context):
    a, b = base(target, "TRK-552"), base(context, "TRK-778")
    out = compose(DifficultyArtifact.from_base(a), b, target)
    assert out.document == a.canonical_text + "\n\n" + b.canonical_text
    assert out.gold == a.gold and out.evidence == a.evidence
    assert out.base.provider_provenance == a.provider_provenance
    assert UniqueGoldGate().validate(out).passed and TaskContractGate().validate(out).passed


@pytest.mark.parametrize("anchor", ["Bob", "Cara", "Dana"])
def test_three_records(anchor):
    a, b, c = base("Bob", "TRK-552"), base("Cara", "TRK-778"), base("Dana", "TRK-993")
    first = compose(DifficultyArtifact.from_base(a), b, "Bob")
    if anchor == "Bob":
        assert compose(first, c, anchor).gold == a.gold
    else:
        assert (first.document + c.canonical_text).count(anchor) == 1
        with pytest.raises(ValueError, match="TARGET_GOLD_IDENTITY_MISMATCH"):
            compose(first, c, anchor)


def test_unique_appended_anchor_rejected_without_mutation():
    a = DifficultyArtifact.from_base(base("Bob", "TRK-552")); before = deepcopy(a)
    with pytest.raises(ValueError, match="TARGET_GOLD_IDENTITY_MISMATCH"):
        compose(a, base("Cara", "TRK-778"), "Cara")
    assert a == before


@pytest.mark.parametrize("change", ["gold", "evidence", "instruction", "identity"])
def test_final_gates_reject_tampering(change):
    out = compose(DifficultyArtifact.from_base(base("Bob", "TRK-552")), base("Cara", "TRK-778"), "Bob")
    if change == "gold": out.gold["tracking_code"] = "TRK-778"
    elif change == "evidence": out.evidence[0]["record_key"] = "Cara"
    elif change == "instruction": out.instruction = out.instruction.replace("Bob", "Cara")
    else: out.metadata["target_identity"]["target_record_id"] = "Cara"
    for gate in (UniqueGoldGate(), TaskContractGate()):
        assert gate.validate(out).reason == "TARGET_GOLD_IDENTITY_MISMATCH"


def test_missing_identity_fails_closed():
    a = base("Bob", "TRK-552"); a.evidence[0].pop("record_key")
    with pytest.raises(ValueError, match="TARGET_GOLD_IDENTITY_MISMATCH"):
        compose(DifficultyArtifact.from_base(a), base("Cara", "TRK-778"), "Bob")
