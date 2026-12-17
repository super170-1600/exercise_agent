from __future__ import annotations

from .models import ExtremeResult


def select_extreme(results: list[ExtremeResult], budget: int) -> list[ExtremeResult]:
    eligible = [row for row in results if row.accepted]
    def rank(row: ExtremeResult):
        profile = row.profile
        m0_safe = profile.m0_gold_rank in {None, 1}
        observed = (profile.delta_entropy or 0.0) - (profile.delta_margin or 0.0)
        return (m0_safe, profile.schema_difficulty + profile.content_binding_difficulty, observed, profile.structural_difficulty, row.candidate.sample_id)
    return sorted(eligible, key=rank, reverse=True)[:budget]
