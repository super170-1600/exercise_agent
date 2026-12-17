from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from .target_matcher import match_target

CONNECTOR_PATTERN = re.compile(r"^(?:\s|,|-)*(?:is|was|are|were|of|:|=|为|是|：)(?:\s|,|-)*$", re.IGNORECASE)
DATE_RE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
MONEY_RE = re.compile(r"(?<!\w)(?:[$¥€£]\s*\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s*(?:USD|GBP|EUR|CNY|RMB|JPY))(?!\w)", re.IGNORECASE)
PERCENT_RE = re.compile(r"(?<!\w)\d+(?:\.\d+)?\s*%(?!\w)")
ID_RE = re.compile(r"\b(?=[A-Za-z0-9-]{4,}\b)(?=[A-Za-z0-9-]*[A-Za-z])(?=[A-Za-z0-9-]*\d)[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b")
NUMBER_RE = re.compile(r"(?<![\w.-])\d+(?:\.\d+)?(?![\w.-])")


def normalize_field_surface(field: str) -> str:
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(field))
    return re.sub(r"[\s_-]+", " ", value).strip().casefold()


def _field_spans(text: str, surface: str):
    pattern = r"\s+".join(re.escape(part) for part in surface.split())
    return [(match.start(), match.end()) for match in re.finditer(rf"(?<!\w){pattern}(?!\w)", text, re.IGNORECASE)]


def _token_distance(text: str, left_end: int, right_start: int) -> int:
    return len(re.findall(r"\w+", text[left_end:right_start], re.UNICODE))


def score_direct_cue(text: str, field_values: list[tuple[str, str]], max_token_distance: int = 6) -> dict[str, Any]:
    rows, direct_count, matched_count, seen = [], 0, 0, set()
    for field, value in field_values:
        key = (field.casefold(), value.casefold())
        if key in seen:
            continue
        seen.add(key)
        value_match = match_target(text, value)
        if not value_match.matched:
            rows.append({"field": field, "value": value, "matched": False, "direct_cue": False, "matched_field_surface": None, "distance": None})
            continue
        matched_count += 1
        surface = normalize_field_surface(field)
        best = None
        for field_start, field_end in _field_spans(text, surface):
            for value_start, _ in value_match.spans:
                if value_start < field_end:
                    continue
                distance = _token_distance(text, field_end, value_start)
                between = text[field_end:value_start]
                if distance <= max_token_distance and CONNECTOR_PATTERN.fullmatch(between):
                    best = distance if best is None else min(best, distance)
        direct = best is not None
        direct_count += int(direct)
        rows.append({"field": field, "value": value, "matched": True, "direct_cue": direct, "matched_field_surface": surface if direct else None, "distance": best})
    return {"matched_targets": matched_count, "direct_target_count": direct_count, "score": direct_count / matched_count if matched_count else 0.0, "max_token_distance": max_token_distance, "targets": rows}


def value_type(value: str) -> str:
    stripped = value.strip()
    if DATE_RE.fullmatch(stripped): return "DATE"
    if MONEY_RE.fullmatch(stripped): return "MONEY"
    if PERCENT_RE.fullmatch(stripped): return "PERCENTAGE"
    if ID_RE.fullmatch(stripped): return "ID-like"
    if NUMBER_RE.fullmatch(stripped): return "NUMBER"
    return "TEXT"


def _typed_values(text: str, kind: str) -> list[str]:
    regex = {"DATE": DATE_RE, "MONEY": MONEY_RE, "PERCENTAGE": PERCENT_RE, "ID-like": ID_RE}.get(kind)
    if regex:
        return [match.group(0).strip() for match in regex.finditer(text)]
    if kind == "NUMBER":
        occupied = [match.span() for regex in (DATE_RE, MONEY_RE, PERCENT_RE, ID_RE) for match in regex.finditer(text)]
        return [match.group(0) for match in NUMBER_RE.finditer(text) if not any(start <= match.start() < end for start, end in occupied)]
    return []


def score_distractor(text: str, field_values: list[tuple[str, str]]) -> dict[str, Any]:
    rows, available_count, with_distractor, seen = [], 0, 0, set()
    for field, value in field_values:
        key = (field.casefold(), value.casefold())
        if key in seen:
            continue
        seen.add(key)
        matched = match_target(text, value).matched
        kind = value_type(value)
        available = matched and kind != "TEXT"
        candidates = []
        if available:
            available_count += 1
            candidates = list(dict.fromkeys(candidate for candidate in _typed_values(text, kind) if candidate.casefold() != value.casefold()))
            with_distractor += int(bool(candidates))
        rows.append({"field": field, "value": value, "type": kind, "matched": matched, "distractor_available": available, "distractor_count": len(candidates), "distractors": candidates})
    return {"score": with_distractor / available_count if available_count else 0.0, "available": available_count > 0, "available_target_count": available_count, "targets_with_distractor": with_distractor, "targets": rows}


def score_direct_cue_from_spans(text: str, gold_spans: list[dict], max_token_distance: int = 6) -> dict[str, Any]:
    rows, available_count, direct_count = [], 0, 0
    for span in gold_spans:
        if not span.get("gold_span_available"):
            rows.append({**span, "direct_cue_available": False, "direct_cue": None, "reason": "gold_span_unavailable"})
            continue
        surface = span["surface_lineage"]["selected_surface"]
        value_start = span["span_start"]
        candidates = [(start, end) for start, end in _field_spans(text[:value_start], surface)]
        local = []
        for start, end in candidates:
            distance = _token_distance(text, end, value_start)
            if distance <= max_token_distance:
                local.append((distance, start, end, text[end:value_start]))
        if not local:
            rows.append({**span, "direct_cue_available": False, "direct_cue": None, "matched_field_surface": None, "distance": None, "reason": "surface_lineage_no_longer_recoverable_after_free_paraphrase"})
            continue
        available_count += 1
        distance, _, _, between = min(local)
        direct = bool(CONNECTOR_PATTERN.fullmatch(between) or not re.search(r"\w", between, re.UNICODE))
        direct_count += int(direct)
        rows.append({**span, "direct_cue_available": True, "direct_cue": direct, "matched_field_surface": surface, "distance": distance, "reason": "surface_and_connector_near_gold_span" if direct else "surface_recovered_but_not_directly_linked"})
    return {"score": direct_count / available_count if available_count else None, "available": available_count > 0, "available_target_count": available_count, "direct_target_count": direct_count, "max_token_distance": max_token_distance, "targets": rows}


def _record_identity(span: dict):
    return ("index", span["record_index"]) if span.get("record_index") is not None else ("key", span.get("record_key"))


def score_record_aware_distractor(gold_spans: list[dict]) -> dict[str, Any]:
    rows, available_count, with_distractor = [], 0, 0
    usable = [span for span in gold_spans if span.get("gold_span_available")]
    for span in gold_spans:
        kind = value_type(span["value"])
        record_identity = _record_identity(span)
        available = span.get("gold_span_available", False) and kind != "TEXT" and record_identity[1] is not None
        distractors = []
        if available:
            available_count += 1
            for other in usable:
                if other is span or _record_identity(other) != record_identity:
                    continue
                if value_type(other["value"]) == kind and other["value"].casefold() != span["value"].casefold():
                    distractors.append({"field": other["field"], "value": other["value"], "span_start": other["span_start"], "span_end": other["span_end"], "gold_span_excluded_from_global_search": True})
            with_distractor += int(bool(distractors))
        rows.append({"record_index": span.get("record_index"), "record_key": span.get("record_key"), "field": span["field"], "value": span["value"], "type": kind, "distractor_available": available, "distractor_count": len(distractors), "distractors": distractors})
    return {"score": with_distractor / available_count if available_count else None, "available": available_count > 0, "available_target_count": available_count, "targets_with_distractor": with_distractor, "cross_record_gold_excluded": True, "targets": rows}


def score_fed(tsc_score: float, direct_cue: dict[str, Any], distractor: dict[str, Any], tsc_level: str | None = None, compatibility_direct_cue: float = 0.0, compatibility_distractor: float = 0.0) -> dict[str, Any]:
    dc_available, dist_available = bool(direct_cue["available"]), bool(distractor["available"])
    dc = direct_cue["score"] if dc_available else compatibility_direct_cue
    dist = distractor["score"] if dist_available else compatibility_distractor
    complete = dc_available and dist_available
    score = (float(tsc_score) + (1.0 - float(dc)) + float(dist)) / 3.0
    high_rule = (tsc_level == "high" and dc <= 0.5 and dist > 0) if complete else "unavailable"
    return {"version": "fed_v1_1", "tsc": float(tsc_score), "direct_cue": direct_cue, "distractor": distractor, "components": {"syntactic": float(tsc_score), "cue_difficulty": 1.0 - float(dc), "distractor": float(dist)}, "score": score, "level": "pending", "fed_complete": complete, "calculation_mode": "complete" if complete else "legacy_compatibility", "compatibility_values": None if complete else {"direct_cue": compatibility_direct_cue, "distractor": compatibility_distractor}, "fed_high_rule": high_rule}
