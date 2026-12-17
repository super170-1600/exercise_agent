from __future__ import annotations

import math
from collections import Counter
from typing import Any

from .dependency_parser import DependencyParser, ParsedDocument
from .metrics import CLAUSE_CAP, CLAUSE_RELATIONS, DEPTH_CAP, DISTANCE_CAP


class DualViewComplexityScorer:
    """Diagnostic global view plus an unchanged existing-TSC target view."""

    def __init__(self, parser: DependencyParser, depth_cap: int = DEPTH_CAP, distance_cap: int = DISTANCE_CAP, clause_cap: int = CLAUSE_CAP):
        self.parser, self.depth_cap, self.distance_cap, self.clause_cap = parser, depth_cap, distance_cap, clause_cap

    def score_global(self, text: str) -> dict[str, Any]:
        document = self.parser.parse(text)
        relations = Counter(token.dependency for token in document.tokens)
        if len(relations) <= 1:
            entropy = 0.0
        else:
            total = sum(relations.values())
            raw_entropy = -sum((count / total) * math.log(count / total) for count in relations.values())
            entropy = min(max(raw_entropy / math.log(len(relations)), 0.0), 1.0)
        depths = [_root_depth(document, token.index) for token in document.tokens]
        depth_mean = sum(depths) / len(depths) if depths else 0.0
        depth_max = max(depths, default=0)
        depth_score = min(depth_mean / self.depth_cap, 1.0)
        edges = [token for token in document.tokens if token.head != token.index]
        distances = [abs(token.head - token.index) for token in edges]
        distance_mean = sum(distances) / len(distances) if distances else 0.0
        distance_max = max(distances, default=0)
        distance_score = min(distance_mean / self.distance_cap, 1.0)
        clause_count = sum(token.dependency in CLAUSE_RELATIONS for token in edges)
        clause_ratio = clause_count / len(edges) if edges else 0.0
        clause_score = min(clause_count / self.clause_cap, 1.0)
        score = (entropy + depth_score + distance_score + clause_score) / 4.0
        return {"available": True, "dependency_entropy": entropy, "tree_depth_mean_raw": depth_mean, "tree_depth_max_raw": depth_max, "tree_depth_score": depth_score, "dependency_distance_mean": distance_mean, "dependency_distance_max": distance_max, "dependency_distance_score": distance_score, "complex_clause_count": clause_count, "total_edges": len(edges), "clause_ratio": clause_ratio, "clause_score": clause_score, "score": score}

    def profile(self, text: str, target_score: float | None, target_available: bool) -> dict[str, Any]:
        return {"version": "dvsc_v0", "global": self.score_global(text), "target": {"available": bool(target_available and target_score is not None), "source": "existing_tsc_v1", "score": float(target_score) if target_available and target_score is not None else None}, "diagnostic": {"global_level": "pending", "target_level": "pending" if target_available else "unavailable", "quadrant": "pending" if target_available else "target_unavailable"}}


def assign_diagnostic(profile: dict[str, Any], global_q66: float, target_q66: float) -> None:
    global_high = profile["global"]["score"] > global_q66
    target_available = profile["target"]["available"]
    target_high = target_available and profile["target"]["score"] > target_q66
    profile["diagnostic"]["global_level"] = "relative_global_high" if global_high else "relative_global_not_high"
    profile["diagnostic"]["target_level"] = "relative_target_high" if target_high else "relative_target_not_high" if target_available else "unavailable"
    profile["diagnostic"]["quadrant"] = "target_unavailable" if not target_available else "joint_structural" if global_high and target_high else "context_dominant" if global_high else "target_dominant" if target_high else "simple"


def _root_depth(document: ParsedDocument, index: int) -> int:
    depth, current, seen = 0, index, set()
    while document.tokens[current].head != current and current not in seen:
        seen.add(current); current = document.tokens[current].head; depth += 1
    return depth
