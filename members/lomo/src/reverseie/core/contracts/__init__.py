"""Stable data contracts shared across ReverseIE framework layers."""

from ..schemas import TaskPair
from .assets import GeneratedDataAssetMetadata
from .fusion import (
    CompetitionSentenceFusionInput,
    CompetitionSentenceFusionResult,
    FusionAuditView,
    FusionContext,
    FusionLineageView,
    FusionSample,
    SentenceFusionInput,
    SentenceFusionResult,
)
from .negative import (
    CompetitionNegativeProvenance,
    CompetitionNegativeValidation,
    NegativeChangeView,
    NegativeSample,
    CalibratedNegativeSample,
)
from .task import GoldLineageEntryView, GoldLineageView
from .validation import ValidationIssue, ValidationResult
from .selection import SelectionConstraint, SelectionSpec, TargetSelector

__all__ = [
    "CompetitionSentenceFusionInput",
    "CompetitionSentenceFusionResult",
    "SelectionConstraint",
    "SelectionSpec",
    "TargetSelector",
    "FusionAuditView",
    "FusionContext",
    "FusionLineageView",
    "FusionSample",
    "SentenceFusionInput",
    "SentenceFusionResult",
    "GeneratedDataAssetMetadata",
    "GoldLineageEntryView",
    "GoldLineageView",
    "NegativeChangeView",
    "NegativeSample",
    "CalibratedNegativeSample",
    "CompetitionNegativeProvenance",
    "CompetitionNegativeValidation",
    "TaskPair",
    "ValidationIssue",
    "ValidationResult",
]
