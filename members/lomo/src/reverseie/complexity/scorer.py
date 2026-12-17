from __future__ import annotations

from dataclasses import replace
from typing import Any

from reverseie.core import CanonicalSample
from .dependency_parser import DependencyParser
from .metrics import clause_complexity, dependency_depth, dependency_entropy, neighborhood, target_distance, token_indices_for_span
from .target_matcher import extract_target_values, match_target


class TSCScorer:
    def __init__(self, parser: DependencyParser, config: dict[str, Any]):
        self.parser, self.config = parser, config

    def score(self, sample: CanonicalSample) -> CanonicalSample:
        if sample.task != "ondemand":
            return sample
        values = extract_target_values(sample.target)
        gold_spans = [span for span in sample.metadata.get("gold_spans", []) if span.get("gold_span_available", True)]
        if gold_spans:
            targets = [{"value": span["value"], "matched": True, "start": span["span_start"], "end": span["span_end"], "occurrence_count": 1, "localization_source": span.get("span_source", "gold_span"), "record_index": span.get("record_index"), "field": span.get("field")} for span in gold_spans]
        else:
            matches = [match_target(sample.source_text, value) for value in values]
            targets = [{"value": match.value, "matched": match.matched, "start": match.start, "end": match.end, "occurrence_count": match.occurrence_count, "localization_source": "target_matcher"} for match in matches]
        document = self.parser.parse(sample.source_text)
        computed = []
        for target_index, target in enumerate(targets):
            anchors = token_indices_for_span(document, target["start"], target["end"]) if target["matched"] else ()
            if anchors:
                nodes = neighborhood(document, anchors, int(self.config["dependency_radius"]))
                computed.append({
                    **target, "target_index": target_index, "matched": True,
                    "span": [target["start"], target["end"]], "anchors": anchors,
                    "dependency_entropy": dependency_entropy(document, nodes),
                    "dependency_depth": dependency_depth(document, anchors, int(self.config["depth_cap"])),
                    "clause_complexity": clause_complexity(document, nodes, int(self.config["clause_cap"])),
                })
        distance, distance_available = target_distance(document, [item["anchors"] for item in computed], int(self.config["distance_cap"]))
        weights = self.config["weights"]
        target_rows = []
        for target_index, target in enumerate(targets):
            item = next((row for row in computed if row["target_index"] == target_index), None)
            if item:
                score = (
                    weights["dependency_entropy"] * item["dependency_entropy"]
                    + weights["dependency_depth"] * item["dependency_depth"]
                    + weights["target_distance"] * distance
                    + weights["clause_complexity"] * item["clause_complexity"]
                )
                target_rows.append({k: v for k, v in item.items() if k not in {"anchors", "start", "end", "target_index"}} | {"target_distance": distance, "score": score})
            else:
                target_rows.append({k: v for k, v in target.items() if k not in {"start", "end"}})
        scores = [row["score"] for row in target_rows if row["matched"]]
        mean_metric = lambda key: sum(row[key] for row in target_rows if row["matched"]) / len(scores) if scores else None
        payload = {
            "version": self.config["version"], "dependency_radius": int(self.config["dependency_radius"]),
            "target_count": len(targets), "matched_target_count": len(scores),
            "target_match_rate": len(scores) / len(targets) if targets else 0.0,
            "dependency_entropy": mean_metric("dependency_entropy"),
            "dependency_depth": mean_metric("dependency_depth"),
            "target_distance": distance, "target_distance_available": distance_available,
            "clause_complexity": mean_metric("clause_complexity"),
            "score_mean": sum(scores) / len(scores) if scores else None,
            "score_max": max(scores) if scores else None,
            "level": "pending" if scores else "unavailable", "targets": target_rows,
        }
        metadata = dict(sample.metadata)
        metadata["syntactic_complexity"] = payload
        return replace(sample, metadata=metadata)
