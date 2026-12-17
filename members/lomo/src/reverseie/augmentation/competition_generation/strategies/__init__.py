"""Deprecated strategy names; all behavior delegates to input-context patterns."""
from ..patterns import CompetitionContext, CompetitionSchema, CompetitionPattern, PATTERNS, get_pattern

CompetitionSample = CompetitionContext
CompetitionStrategy = CompetitionPattern
STRATEGIES = PATTERNS


def get_strategy(competition_type="row", **options):
    return get_pattern(competition_type, **options)
