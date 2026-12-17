from __future__ import annotations

import re
from collections import Counter
from typing import Any

from reverseie.complexity.target_matcher import match_target

CONNECTORS = ("while", "which", "that", "and", "although", "whereas", "而", "同时", "其中", "并且", "此外")
DIRECT_LINKS = r"(?:is|was|are|were|equals|:|=|为|是)"


def field_value_pairs(target: Any) -> list[tuple[str, str]]:
    pairs = []
    if isinstance(target, dict) and isinstance(target.get("rows"), list):
        for row in target["rows"]:
            if isinstance(row, dict):
                pairs.extend((str(field), str(value)) for field, value in row.items() if value is not None)
    return pairs


def analyze_patterns(text: str, target: Any, max_same_connector_count: int = 2, reject_repeated_field_value_pattern: bool = True) -> dict:
    counts = Counter()
    for connector in CONNECTORS:
        pattern = re.escape(connector) if any(ord(char) > 127 for char in connector) else rf"\b{re.escape(connector)}\b"
        counts[connector] = len(re.findall(pattern, text, flags=re.IGNORECASE))
    repeated_connectors = {key: value for key, value in counts.items() if value > max_same_connector_count}
    pairs, directly_expressed, matched = field_value_pairs(target), 0, 0
    for field, value in pairs:
        if not match_target(text, value).matched:
            continue
        matched += 1
        field_words = re.escape(field.replace("_", " ")).replace(r"\ ", r"[ _]+")
        pattern = rf"\b{field_words}\b\s*{DIRECT_LINKS}\s*{re.escape(value)}"
        if re.search(pattern, text, flags=re.IGNORECASE):
            directly_expressed += 1
    rate = directly_expressed / matched if matched else 0.0
    repeated_template = reject_repeated_field_value_pattern and directly_expressed >= 3 and rate > 0.5
    reasons = (["REPEATED_CONNECTOR"] if repeated_connectors else []) + (["REPEATED_FIELD_VALUE_TEMPLATE"] if repeated_template else [])
    return {"passed": not reasons, "connector_counts": dict(counts), "repeated_connectors": repeated_connectors, "directly_expressed_targets": directly_expressed, "matched_targets": matched, "direct_cue_rate": rate, "repeated_field_value_pattern": repeated_template, "reject_reasons": reasons}
