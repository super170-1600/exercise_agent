from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Any, Iterable


_NUMBER_RE = re.compile(r"(?<![\w.])[+-]?(?:\d[\d,]*)(?:\.\d+)?(?:%|[a-zA-Z]+)?")
_IDENTIFIER_RE = re.compile(r"\b(?=\w*[a-zA-Z])(?=\w*\d)[\w-]+\b")
_TITLE_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b")
_SPACE_RE = re.compile(r"\s+")


def stable_fingerprint(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def schema_fingerprint(spec: dict[str, Any]) -> str:
    field_map = spec.get("field_map") or {}
    types = spec.get("types") or {}
    fields = [
        {"name": field, "type": types.get(field, "string")}
        for field in sorted(field_map)
    ]
    return stable_fingerprint(
        {
            "fields": fields,
            "task_profile": spec.get("task_profile", "reverse_ie"),
        }
    )


def task_structure_fingerprint(pair: Any) -> str:
    get = pair.get if isinstance(pair, dict) else lambda key, default=None: getattr(pair, key, default)
    return stable_fingerprint(
        {
            "header_type": get("header_type"),
            "serializer": get("serializer"),
            "selected_canonical_fields": sorted(get("selected_canonical_fields", []) or []),
        }
    )


def normalize_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text)).casefold()
    return _SPACE_RE.sub(" ", value).strip()


def template_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text))
    value = _TITLE_ENTITY_RE.sub("<entity>", value)
    value = _IDENTIFIER_RE.sub("<id>", value)
    value = _NUMBER_RE.sub("<num>", value)
    return normalize_text(value)


def effective_source_count(counts: dict[str, int] | Counter) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    concentration = sum((count / total) ** 2 for count in counts.values())
    return round(1.0 / concentration, 6) if concentration else 0.0


def duplicate_summary(documents: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(documents)
    total = len(rows)
    exact = Counter(str(row.get("canonical_text", "")) for row in rows)
    normalized = Counter(normalize_text(row.get("canonical_text", "")) for row in rows)
    templates = Counter(template_text(row.get("canonical_text", "")) for row in rows)

    def repeated(counter: Counter) -> int:
        return sum(count - 1 for count in counter.values() if count > 1)

    denominator = max(1, total)
    exact_count = repeated(exact)
    normalized_count = repeated(normalized)
    template_count = repeated(templates)
    return {
        "document_count": total,
        "exact_duplicate_count": exact_count,
        "normalized_duplicate_count": normalized_count,
        "template_duplicate_count": template_count,
        "exact_duplicate_rate": exact_count / denominator,
        "normalized_duplicate_rate": normalized_count / denominator,
        "template_duplicate_rate": template_count / denominator,
    }


def _signature_leaks(
    documents: list[dict[str, Any]], signature
) -> tuple[int, list[dict[str, Any]]]:
    by_signature: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for row in documents:
        split = row.get("split")
        if split not in {"train", "dev", "test"}:
            continue
        by_signature[signature(row.get("canonical_text", ""))][split].append(
            str(row.get("source_dataset") or row.get("source_id") or "unknown")
        )
    leaks = []
    count = 0
    for value, split_rows in by_signature.items():
        if len(split_rows) < 2:
            continue
        split_names = sorted(split_rows)
        count += sum(
            len(split_rows[left]) * len(split_rows[right])
            for index, left in enumerate(split_names)
            for right in split_names[index + 1 :]
        )
        if len(leaks) < 20:
            leaks.append(
                {
                    "signature": hashlib.sha256(value.encode("utf-8")).hexdigest(),
                    "splits": {key: sorted(set(values)) for key, values in split_rows.items()},
                }
            )
    return count, leaks


def cross_split_duplicate_summary(
    documents: Iterable[dict[str, Any]], near_threshold: float = 0.96
) -> dict[str, Any]:
    rows = list(documents)
    exact_count, exact_examples = _signature_leaks(rows, str)
    normalized_count, normalized_examples = _signature_leaks(rows, normalize_text)
    template_count, template_examples = _signature_leaks(rows, template_text)

    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("split") in {"train", "dev", "test"}:
            by_split[row["split"]].append(row)

    near_count = 0
    near_examples = []
    split_names = [name for name in ("train", "dev", "test") if name in by_split]
    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            for left_row in by_split[left]:
                left_text = normalize_text(left_row.get("canonical_text", ""))
                for right_row in by_split[right]:
                    right_text = normalize_text(right_row.get("canonical_text", ""))
                    if not left_text or not right_text or left_text == right_text:
                        continue
                    length_ratio = min(len(left_text), len(right_text)) / max(
                        len(left_text), len(right_text)
                    )
                    if length_ratio < near_threshold:
                        continue
                    matcher = SequenceMatcher(None, left_text, right_text, autojunk=False)
                    if matcher.quick_ratio() < near_threshold:
                        continue
                    score = matcher.ratio()
                    if score < near_threshold:
                        continue
                    near_count += 1
                    if len(near_examples) < 20:
                        near_examples.append(
                            {
                                "left_split": left,
                                "right_split": right,
                                "left_source": left_row.get("source_dataset"),
                                "right_source": right_row.get("source_dataset"),
                                "similarity": round(score, 6),
                            }
                        )

    return {
        "near_threshold": near_threshold,
        "exact_cross_split_pairs": exact_count,
        "normalized_cross_split_pairs": normalized_count,
        "template_cross_split_pairs": template_count,
        "near_cross_split_pairs": near_count,
        "examples": {
            "exact": exact_examples,
            "normalized": normalized_examples,
            "template": template_examples,
            "near": near_examples,
        },
    }


def contribution_report(values: Iterable[str]) -> dict[str, Any]:
    counts = Counter(str(value or "UNSPECIFIED") for value in values)
    total = max(1, sum(counts.values()))
    ratios = {key: count / total for key, count in sorted(counts.items())}
    return {
        "counts": dict(sorted(counts.items())),
        "ratios": ratios,
        "maximum_ratio": max(ratios.values(), default=0.0),
        "effective_count": effective_source_count(counts),
    }


def bootstrap_mean_difference(
    baseline: list[float], candidate: list[float], seed: int = 42, samples: int = 2000
) -> dict[str, float]:
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("BOOTSTRAP_PAIRED_VALUES_REQUIRED")
    import random

    rng = random.Random(seed)
    differences = [right - left for left, right in zip(baseline, candidate)]
    means = []
    for _ in range(samples):
        draw = [rng.choice(differences) for _ in differences]
        means.append(sum(draw) / len(draw))
    means.sort()
    lower_index = math.floor(samples * 0.025)
    upper_index = min(samples - 1, math.ceil(samples * 0.975) - 1)
    return {
        "mean_difference": sum(differences) / len(differences),
        "ci95_lower": means[lower_index],
        "ci95_upper": means[upper_index],
    }
