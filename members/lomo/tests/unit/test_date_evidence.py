import pytest

from reverseie.core import Fact, SourceItem
from reverseie.quality import EvidenceChecker, SourceFieldBinder


def supported(gold: str, text: str, evidence: str, field: str = "issue_date") -> bool:
    fact = Fact("f1", "record-1", field, gold, evidence, "date")
    return EvidenceChecker().is_supported(text, fact)


def test_natural_language_date_supports_iso_datetime_gold():
    text = "The permit was issued on April 26, 2006."
    assert supported("2006-04-26T00:00:00.000", text, "April 26, 2006")


def test_iso_date_surface_is_supported():
    text = "The issue date was 2006-04-26."
    assert supported("2006-04-26", text, "2006-04-26")


def test_different_date_is_not_supported():
    text = "The permit was issued on April 27, 2006."
    assert not supported("2006-04-26", text, "April 27, 2006")


@pytest.mark.parametrize("ambiguous", ["04/05/2006", "05/04/2006"])
def test_ambiguous_numeric_date_is_not_guessed(ambiguous: str):
    text = f"The permit was issued on {ambiguous}."
    assert not supported("2006-04-05", text, ambiguous)


def test_date_normalization_does_not_apply_to_non_date_fields():
    text = "The permit number was April 26, 2006."
    fact = Fact("f1", "record-1", "permit_id", "2006-04-26", "April 26, 2006", "string")
    assert not EvidenceChecker().is_supported(text, fact)


def test_chicago_application_and_issue_roles_bind_to_shared_date_phrase():
    value = "2006-04-26T00:00:00.000"
    evidence = "applied for and issued on April 26, 2006"
    text = f"The permit was {evidence}."
    source = SourceItem(
        "chicago-1",
        "building_permit",
        "en",
        [{
            "application_date": value,
            "issue_date": value,
            "_record_key": "permit-1",
        }],
    )
    reported = [
        {
            "fact_id": "application",
            "record_key": "record_1",
            "canonical_field": "application_date",
            "value": value,
            "evidence": evidence,
            "semantic_type": "date",
        },
        {
            "fact_id": "issue",
            "record_key": "record_1",
            "canonical_field": "issue_date",
            "value": value,
            "evidence": evidence,
            "semantic_type": "date",
        },
    ]

    _, bindings = SourceFieldBinder().bind(source, text, reported)

    assert {(binding.canonical_field, binding.status) for binding in bindings} == {
        ("application_date", "SUPPORTED"),
        ("issue_date", "SUPPORTED"),
    }
