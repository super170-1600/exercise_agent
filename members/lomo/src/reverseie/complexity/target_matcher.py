from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

MISSING = {"", "n/a", "na", "none", "null", "-"}


def _valid(value: Any) -> bool:
    return value is not None and str(value).strip().casefold() not in MISSING


def _markdown_values(table: str) -> list[str] | None:
    lines = [line.strip() for line in table.splitlines() if line.strip().startswith("|") and line.strip().endswith("|")]
    if len(lines) < 2:
        return None
    cells = [[cell.strip() for cell in line[1:-1].split("|")] for line in lines]
    separator = cells[1]
    if not separator or not all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in separator):
        return None
    return [cell for row in cells[2:] for cell in row if _valid(cell)]


def extract_target_values(target: Any) -> list[str]:
    """Conservatively extract leaf gold values; table headers are excluded."""
    values: list[Any] = []
    if isinstance(target, str):
        markdown = _markdown_values(target)
        values.extend(markdown if markdown is not None else [target])
    elif isinstance(target, dict):
        if isinstance(target.get("rows"), list):
            for row in target["rows"]:
                if isinstance(row, dict):
                    values.extend(row.values())
                elif isinstance(row, list):
                    values.extend(row)
        else:
            for key, value in target.items():
                if key not in {"columns", "headers", "schema"}:
                    values.extend(extract_target_values(value) if isinstance(value, (dict, list)) else [value])
    elif isinstance(target, list):
        for value in target:
            values.extend(extract_target_values(value) if isinstance(value, (dict, list)) else [value])
    elif _valid(target):
        values.append(target)
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not _valid(value):
            continue
        text = str(value).strip()
        key = text.casefold()
        if key not in seen:
            seen.add(key)
            result.append(text)
    return result


@dataclass(frozen=True)
class TargetMatch:
    value: str
    matched: bool
    start: int | None = None
    end: int | None = None
    occurrence_count: int = 0
    spans: tuple[tuple[int, int], ...] = ()


def match_target(source_text: str, value: str) -> TargetMatch:
    normalized = value.strip()
    if not normalized:
        return TargetMatch(value, False)
    pieces = re.split(r"\s+", normalized)
    pattern = r"\s+".join(re.escape(piece) for piece in pieces)
    spans = tuple((match.start(), match.end()) for match in re.finditer(pattern, source_text, flags=re.IGNORECASE))
    if not spans:
        return TargetMatch(value, False)
    return TargetMatch(value, True, spans[0][0], spans[0][1], len(spans), spans)
