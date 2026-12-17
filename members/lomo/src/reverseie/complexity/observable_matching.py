"""Versioned literal/numeric/date alignment using final text characters only."""
from bisect import bisect_right
from datetime import date
from decimal import Decimal, InvalidOperation
import re
from typing import Any

MATCHING_VERSION = "observable-matching-v1"
GROUP_VERSION = "punctuation-newline-groups-v1"
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?"
NUMBER_TOKEN = re.compile(r"(?<![\w.,/+:\-])" + NUMBER + r"(?![\w/:]|[.,\-]\d)")
MONTHS = {name: i for i, names in enumerate([
    ("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"),
    ("may",), ("jun", "june"), ("jul", "july"), ("aug", "august"),
    ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"),
    ("dec", "december")], 1) for name in names}
MONTH = "(?:" + "|".join(sorted(MONTHS, key=len, reverse=True)) + ")"
DATE_TOKEN = re.compile(
    r"(?<!\w)(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}/\d{1,2}/\d{4}|"
    + MONTH + r"\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,\s*|\s+)\d{4}|"
    + r"\d{1,2}(?:st|nd|rd|th)?\s+" + MONTH + r"\.?\s+\d{4})(?!\w)", re.IGNORECASE)
GROUP_END = re.compile(r"[。！？]+[\"'”’)]*|[.!?]+[\"'”’)]*(?=\s|$)|\r?\n+")


def numeric_value(value: Any) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    raw = str(value).strip()
    if not re.fullmatch(NUMBER, raw):
        return None
    # Padded identifiers are strings, not amounts (007 must not equal 7).
    unsigned = raw.lstrip("+-").split("e")[0].split("E")[0]
    if len(unsigned) > 1 and unsigned.startswith("0") and unsigned[1].isdigit():
        return None
    try:
        result = Decimal(raw.replace(",", ""))
        return result if result.is_finite() else None
    except InvalidOperation:
        return None


def date_value(value: str) -> date | None:
    value = value.strip().lower()
    iso = re.fullmatch(r"(\d{4})([-/])(\d{1,2})\2(\d{1,2})", value)
    slash = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", value)
    month_first = re.fullmatch(r"(" + MONTH + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,\s*|\s+)(\d{4})", value)
    day_first = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?\s+(" + MONTH + r")\.?\s+(\d{4})", value)
    if iso:
        y, m, d = int(iso[1]), int(iso[3]), int(iso[4])
    elif slash:
        a, b, y = int(slash[1]), int(slash[2]), int(slash[3])
        if a <= 12 and b <= 12:
            return None  # No locale is inferred, even if the two happen to equal.
        d, m = (a, b) if a > 12 else (b, a)
    elif month_first:
        y, m, d = int(month_first[3]), MONTHS[month_first[1]], int(month_first[2])
    elif day_first:
        y, m, d = int(day_first[3]), MONTHS[day_first[2]], int(day_first[1])
    else:
        return None
    try:
        return date(y, m, d)
    except ValueError:
        return None


def value_matches(text: str, value: Any) -> list[dict]:
    """Union all permitted matches; an exact hit cannot hide a second normalized hit."""
    literal = str(value)
    number = numeric_value(value)
    day = date_value(literal) if isinstance(value, str) else None
    matches: dict[tuple[int, int], set[str]] = {}
    if number is not None:
        for match in NUMBER_TOKEN.finditer(text):
            if numeric_value(match[0]) == number:
                matches.setdefault(match.span(), set()).add("numeric")
    else:
        # Exact surface, bounded against matching a substring of an identifier.
        start = 0
        while literal and (start := text.find(literal, start)) >= 0:
            end = start + len(literal)
            def identifier(char):
                return char.isascii() and (char.isalnum() or char == "_")
            left_ok = not identifier(literal[0]) or start == 0 or not identifier(text[start - 1])
            right_ok = not identifier(literal[-1]) or end == len(text) or not identifier(text[end])
            if left_ok and right_ok:
                matches.setdefault((start, end), set()).add("exact")
            start += 1
    if day is not None:
        for match in DATE_TOKEN.finditer(text):
            if date_value(match[0]) == day:
                matches.setdefault(match.span(), set()).add("date")
    return [{"start": a, "end": b, "text": text[a:b], "methods": sorted(methods)}
            for (a, b), methods in sorted(matches.items())]


def align_values(text: str, units: list[dict]) -> tuple[list[tuple[int, int]] | None, list[dict]]:
    audit, spans = [], []
    complete = True
    for unit in units:
        matches = value_matches(text, unit["value"])
        reason = "gold_value_missing" if not matches else "gold_value_ambiguous" if len(matches) > 1 else None
        audit.append({**unit, "matches": matches, "reason": reason})
        if reason:
            complete = False
        else:
            spans.append((matches[0]["start"], matches[0]["end"]))
    return (spans if complete else None), audit


def evidence_groups(text: str, spans: list[tuple[int, int]]) -> tuple[list[str] | None, list[int]]:
    boundaries = sorted({match.end() for match in GROUP_END.finditer(text) if match.end() < len(text)})
    groups = []
    for start, end in spans:
        first, last = bisect_right(boundaries, start), bisect_right(boundaries, end - 1)
        if first != last:
            return None, boundaries
        groups.append(f"group:{first}")
    return groups, boundaries
