"""Sample intact source rows; never synthesize competitor values."""
from copy import deepcopy
from difflib import SequenceMatcher
from decimal import Decimal, InvalidOperation
from typing import Any, Sequence


class NaturalRowDistractorSampler:
    def sample(self, source_table: Sequence[dict[str, Any]], target_row: dict[str, Any],
               selected_schema: Sequence[str], target_fields: Sequence[str], *,
               entity_fields: Sequence[str], count: int = 2) -> list[dict[str, Any]]:
        """Return target first, then compatible rows ordered by value similarity.

        All fields are canonical names. Entity fields explicitly identify the
        subject, and must be part of the selected schema. Returned rows are full
        copies of source records, not independently recombined field values.
        """
        fields, targets, entities = tuple(selected_schema), tuple(target_fields), tuple(entity_fields)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("distractor count must be a nonnegative integer")
        if not fields or not targets or not entities or not set(targets + entities) <= set(fields):
            raise ValueError("Selected schema must include target and entity fields")
        if set(targets) & set(entities):
            raise ValueError("Entity and target fields must be disjoint")
        if any(key not in target_row or target_row[key] is None for key in fields):
            raise ValueError("Target row must contain non-null selected fields")
        if not any(row == target_row for row in source_table):
            raise ValueError("Target row must belong to the source table")
        identity = tuple(target_row[key] for key in entities)
        ranked = []
        seen_rows = []
        for index, row in enumerate(source_table):
            if row == target_row or row in seen_rows:
                continue
            if any(key not in row or row[key] is None or type(row[key]) is not type(target_row[key]) for key in fields):
                continue
            if tuple(row[key] for key in entities) == identity:
                continue
            if not any(row[key] != target_row[key] for key in targets):
                continue
            seen_rows.append(row)
            similarity = sum(self._similarity(target_row[key], row[key]) for key in targets) / len(targets)
            ranked.append((-similarity, index, row))
        ranked.sort(key=lambda item: (item[0], item[1]))
        return deepcopy([target_row, *[item[2] for item in ranked[:count]]])

    @staticmethod
    def _similarity(left: Any, right: Any) -> float:
        if left == right:
            return 1.0
        try:
            a, b = Decimal(str(left).replace(",", "")), Decimal(str(right).replace(",", ""))
            if a.is_finite() and b.is_finite():
                return float(1 / (1 + abs(a - b) / max(abs(a), abs(b), Decimal(1))))
        except (InvalidOperation, ValueError):
            pass
        return SequenceMatcher(None, str(left).casefold(), str(right).casefold()).ratio()
