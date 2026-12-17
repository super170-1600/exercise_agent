from __future__ import annotations

import re
from datetime import date, datetime

from reverseie.core import Fact, GeneratedDocument
from reverseie.core.contracts import ValidationIssue, ValidationResult


_NUMERIC_TOKEN = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _numeric_tokens(text: str) -> list[float]:
    """Extract complete numeric tokens (not substrings of larger numbers)."""
    return [float(token.replace(",", "")) for token in _NUMERIC_TOKEN.findall(text)]


class EvidenceChecker:
    _DATE_FIELDS = {"application_date", "expiry_date", "issue_date", "review_date"}
    _DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%B %d, %Y", "%b %d, %Y")
    # Two-digit-year numeric dates, resolved with an explicit century cutoff when
    # configured. "%m/%d/%y" reflects the source data's US month-first convention
    # (e.g. arxiv "12/1/95" == December 1, 1995).
    _TWO_DIGIT_YEAR_FORMATS = ("%m/%d/%y", "%y/%m/%d", "%y-%m-%d")
    _DATE_SURFACES = (
        re.compile(r"\b\d{4}[-/]\d{2}[-/]\d{2}\b"),
        re.compile(r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},\s+\d{4}\b", re.IGNORECASE),
        # Two-digit-year numeric date surface (e.g. "1/1/95"). Deliberately not a
        # bare 4-digit year, which would misread "The 1980 Atlanta Hawks".
        re.compile(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2}\b"),
    )

    def __init__(self, *, date_config: dict | None = None, alias_config: dict | None = None):
        cutoff = (date_config or {}).get("two_digit_year_cutoff")
        self._two_digit_year_cutoff = cutoff if isinstance(cutoff, int) and 0 <= cutoff <= 99 else None
        # Normalize alias keys (field -> {value -> [expressions]}) to casefolded
        # keys for a stable lookup; keep the original accepted expressions.
        self._alias_config: dict[str, dict[str, list[str]]] = {}
        for field, field_map in (alias_config or {}).items():
            normalized: dict[str, list[str]] = {}
            for value, expressions in field_map.items():
                if isinstance(expressions, str):
                    expressions = [expressions]
                normalized[str(value).casefold().strip()] = [str(e) for e in expressions]
            self._alias_config[field] = normalized

    def _resolve_two_digit_year(self, two_digit: int) -> int:
        # two_digit in 0..99. Century follows the configured cutoff convention:
        # yy <= cutoff -> 20xx, yy > cutoff -> 19xx (POSIX-style; cutoff 68 makes
        # 95 -> 1995, 05 -> 2005).
        return 2000 + two_digit if two_digit <= self._two_digit_year_cutoff else 1900 + two_digit

    @classmethod
    def _is_date_field(cls, canonical_field: str) -> bool:
        name = canonical_field.casefold()
        return name in cls._DATE_FIELDS or "date" in name or name.endswith("_dt")

    def _parse_date(self, value: object) -> date | None:
        text = str(value).strip()
        try:
            return datetime.fromisoformat(text).date()
        except ValueError:
            pass
        for date_format in self._DATE_FORMATS:
            try:
                return datetime.strptime(text, date_format).date()
            except ValueError:
                continue
        if self._two_digit_year_cutoff is not None:
            for date_format in self._TWO_DIGIT_YEAR_FORMATS:
                try:
                    parsed = datetime.strptime(text, date_format)
                    year = self._resolve_two_digit_year(parsed.year % 100)
                    return date(year, parsed.month, parsed.day)
                except ValueError:
                    continue
        return None

    def _date_equivalent(self, value: object, evidence: str) -> bool:
        gold = self._parse_date(value)
        if gold is None:
            return False
        surfaces = [match.group() for pattern in self._DATE_SURFACES for match in pattern.finditer(evidence)]
        parsed = [self._parse_date(surface) for surface in surfaces]
        return any(candidate == gold for candidate in parsed if candidate is not None)

    def _equivalent(self, value, evidence: str, canonical_field: str = "", semantic_type: str = "") -> bool:
        raw = str(value).casefold().replace(",", "").strip()
        seen = str(evidence).casefold().replace(",", "").strip()
        if not raw or not seen:
            return False
        if raw == seen:
            return True
        # Date fields are judged purely by date equivalence; never fall back
        # to substring matching (e.g. "2026-04" must not match "2026-04-26").
        if self._is_date_field(canonical_field):
            return self._date_equivalent(value, evidence)
        # A fact labelled as a date is judged by date equivalence only when the
        # value is a full date; a bare year (e.g. season=1980) falls through to
        # numeric/string matching by its own field semantics.
        if semantic_type.casefold() == "date" and self._parse_date(value) is not None:
            return self._date_equivalent(value, evidence)
        # Field-scoped value synonyms (e.g. sex male -> "man"): explicit,
        # field-bound, word-boundary matched; never a global string replace.
        if self._alias_equivalent(canonical_field, value, evidence):
            return True
        # Numeric values are compared token-to-token. Substring matching is
        # unsafe for numbers: "50.0" is a substring of "150.0", and would
        # otherwise accept a wrong Gold binding.
        value_numbers = _numeric_tokens(raw)
        evidence_numbers = _numeric_tokens(seen)
        if value_numbers:
            if not evidence_numbers:
                return False
            # A date-looking value must not be compared as loose numeric
            # tokens: "2006-04-26" would otherwise match "April 26, 2006"
            # on the shared tokens 26 / 2006.
            if self._parse_date(value) is not None or any(pattern.search(evidence) for pattern in self._DATE_SURFACES):
                return False
            return any(abs(left - right) < 1e-9 for left in value_numbers for right in evidence_numbers)
        # Non-numeric strings: substring containment is safe here.
        return raw in seen or seen in raw

    def _alias_equivalent(self, canonical_field: str, value: object, evidence: str) -> bool:
        field_aliases = self._alias_config.get(canonical_field)
        if not field_aliases:
            return False
        accepted = field_aliases.get(str(value).casefold().strip())
        if not accepted:
            return False
        seen = str(evidence).casefold().replace(",", "").strip()
        return any(re.search(rf"\b{re.escape(expr.casefold())}\b", seen) for expr in accepted)

    def supported(self, document: GeneratedDocument) -> tuple[list[Fact], list[dict]]:
        accepted, rejected = [], []
        for fact in document.facts:
            occurrences = document.canonical_text.count(fact.evidence)
            if occurrences and self._equivalent(fact.value, fact.evidence, fact.canonical_field, fact.semantic_type): accepted.append(fact)
            else: rejected.append({"fact_id":fact.fact_id,"canonical_field":fact.canonical_field,"reject_reason":"GOLD_TEXT_MISMATCH"})
        return accepted, rejected

    def is_supported(self, canonical_text: str, fact: Fact) -> bool:
        return canonical_text.count(fact.evidence) > 0 and self._equivalent(fact.value, fact.evidence, fact.canonical_field, fact.semantic_type)

    def validation_result(
        self, document: GeneratedDocument
    ) -> ValidationResult:
        accepted, rejected = self.supported(document)
        errors = tuple(
            ValidationIssue.from_code(
                row["reject_reason"], details=row
            )
            for row in rejected
        )
        return ValidationResult(
            passed=not errors,
            errors=errors,
            metadata={"accepted": accepted, "rejected": rejected},
        )

    def fact_validation_result(
        self,
        canonical_text: str,
        fact: Fact,
        *,
        error_code: str = "GOLD_TEXT_MISMATCH",
    ) -> ValidationResult:
        passed = self.is_supported(canonical_text, fact)
        return ValidationResult.from_codes(
            errors=() if passed else (error_code,),
            metadata={"fact": fact},
        )
