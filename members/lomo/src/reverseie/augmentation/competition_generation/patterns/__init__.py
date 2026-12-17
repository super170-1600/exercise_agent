"""Input competition patterns, independent of error diagnosis and output negatives."""
from .base import CompetitionContext, CompetitionSchema, CompetitionPattern
from .value import ValuePattern
from .entity import EntityPattern
from .attribute_binding import AttributeBindingPattern
from .row import RowPattern
from .tuple import TuplePattern
from .schema import SchemaPattern
from .temporal import TemporalPattern
from .relation import RelationPattern

PATTERNS = {pattern.competition_pattern: pattern for pattern in (
    ValuePattern, EntityPattern, AttributeBindingPattern, RowPattern, TuplePattern, SchemaPattern, TemporalPattern, RelationPattern,
)}

def get_pattern(competition_pattern="row", **options) -> CompetitionPattern:
    try:
        pattern = PATTERNS[competition_pattern]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unknown competition_pattern: {competition_pattern}") from exc
    return pattern(**options)


def resolve_pattern(competition_pattern=None, competition_type=None):
    """Accept the old field only as an alias; reject contradictory input."""
    if competition_pattern is not None and competition_type is not None and competition_pattern != competition_type:
        raise ValueError("Conflicting competition_pattern and competition_type")
    name = competition_pattern if competition_pattern is not None else competition_type
    name = "row" if name is None else name
    if not isinstance(name, str) or name not in PATTERNS:
        raise ValueError(f"Unknown competition_pattern: {name}")
    return name


__all__ = ["CompetitionContext", "CompetitionSchema", "CompetitionPattern", "get_pattern", "resolve_pattern", "PATTERNS"]
