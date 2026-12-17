"""Regression tests for the config-driven EvidenceChecker extensions (spec c053).

Covers two-digit-year date equivalence, season bare-year handling, field-scoped
value aliases, the deterministic boundary of wrong-binding rejection, and
backward compatibility of the default (unconfigured) checker.
"""
from reverseie.core import Fact
from reverseie.quality import EvidenceChecker


def _check(value, evidence, field, semantic_type="string", checker=None, text=None):
    checker = checker or EvidenceChecker()
    fact = Fact("f1", "record-1", field, value, evidence, semantic_type)
    return checker.is_supported(text or evidence, fact)


# --- two-digit-year dates ---

def test_two_digit_year_date_parses_with_cutoff():
    checker = EvidenceChecker(date_config={"two_digit_year_cutoff": 68})
    assert _check("1/1/95", "published on 1/1/95", "published_date", "date", checker)


def test_two_digit_year_equals_month_name_form():
    checker = EvidenceChecker(date_config={"two_digit_year_cutoff": 68})
    assert _check("12/1/95", "December 1, 1995", "published_date", "date", checker)
    assert _check("1/1/95", "January 1, 1995", "published_date", "date", checker)


def test_two_digit_year_cutoff_maps_95_to_1995():
    checker = EvidenceChecker(date_config={"two_digit_year_cutoff": 68})
    # 95 > 68 -> 1995 (US month-first convention).
    assert _check("12/1/95", "December 1, 1995", "published_date", "date", checker)


def test_two_digit_year_disabled_by_default():
    # The default checker must NOT parse 2-digit years (unchanged behavior).
    assert not _check("1/1/95", "published on 1/1/95", "published_date", "date")


# --- season bare year ---

def test_season_bare_year_not_misread_as_incomplete_date():
    text = "The 1980 Atlanta Hawks had a strong season."
    fact = Fact("f1", "record-1", "season", "1980", "The 1980 Atlanta Hawks", "date")
    assert EvidenceChecker().is_supported(text, fact)


# --- field-scoped aliases ---

def test_sex_male_alias_man():
    checker = EvidenceChecker(alias_config={"sex": {"male": ["man"]}})
    text = "A 63-year-old man presented with chest pain."
    fact = Fact("f1", "record-1", "sex", "male", "man", "categorical")
    assert checker.is_supported(text, fact)


def test_position_pg_alias_point_guard():
    checker = EvidenceChecker(alias_config={"position": {"PG": ["point guard"]}})
    text = "He was the team's starting point guard."
    fact = Fact("f1", "record-1", "position", "PG", "point guard", "category")
    assert checker.is_supported(text, fact)


def test_alias_preserves_negation_in_diagnosis():
    checker = EvidenceChecker(
        alias_config={"diagnosis": {"no heart disease detected": ["no heart disease was detected"]}}
    )
    text = "no heart disease was detected"
    fact = Fact("f1", "record-1", "diagnosis", "no heart disease detected",
                "no heart disease was detected", "diagnosis")
    assert checker.is_supported(text, fact)


def test_alias_is_field_scoped_not_global():
    checker = EvidenceChecker(alias_config={"sex": {"male": ["man"]}})
    # "man" as a sex/male alias must NOT make a different field pass.
    text = "The man reported chest pain."
    fact = Fact("f1", "record-1", "occupation", "male", "man", "category")
    assert not checker.is_supported(text, fact)


def test_alias_word_boundary_does_not_match_woman():
    checker = EvidenceChecker(alias_config={"sex": {"male": ["man"]}})
    # "woman" contains "man" but must NOT match the "man" alias (word boundary).
    text = "A woman presented."
    fact = Fact("f1", "record-1", "sex", "male", "woman", "categorical")
    assert not checker.is_supported(text, fact)


# --- wrong binding: deterministic scope ---

def test_evidence_span_without_value_is_rejected():
    # Value 15 appears nowhere in the reported span -> rejected; mere value
    # presence elsewhere does not pass.
    text = "The student is 15 years old."
    fact = Fact("f1", "record-1", "student_age", 15, "the student", "integer")
    assert not EvidenceChecker().is_supported(text, fact)


def test_mismatched_value_is_rejected():
    text = "The student is 99 years old."
    fact = Fact("f1", "record-1", "student_age", 15, "99", "integer")
    assert not EvidenceChecker().is_supported(text, fact)


# --- backward compatibility ---

def test_default_checker_still_rejects_ambiguous_numeric_date():
    checker = EvidenceChecker()
    text = "The permit was issued on 04/05/2006."
    fact = Fact("f1", "record-1", "issue_date", "2006-04-05", "04/05/2006", "date")
    assert not checker.is_supported(text, fact)


def test_default_checker_date_substring_guard_unchanged():
    # "2026-04" must not substring-match "2026-04-26" (date fields never substring).
    checker = EvidenceChecker()
    text = "Issued 2026-04-26."
    fact = Fact("f1", "record-1", "issue_date", "2026-04", "2026-04-26", "date")
    assert not checker.is_supported(text, fact)
