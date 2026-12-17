"""Natural Candidate Competition Context Generator: constructs inputs, not errors."""
from .row_sampling import NaturalRowDistractorSampler
from .patterns import CompetitionContext, CompetitionSchema, get_pattern
from .strategies import CompetitionSample, get_strategy
from .context_rendering import render_context

from .context_selection import ContextSelectionResult, PROFILES, select_context_pair

__all__ = ["NaturalRowDistractorSampler", "CompetitionContext", "CompetitionSchema",
           "get_pattern", "render_context", "CompetitionSample", "get_strategy",
           "ContextSelectionResult", "PROFILES", "select_context_pair"]
