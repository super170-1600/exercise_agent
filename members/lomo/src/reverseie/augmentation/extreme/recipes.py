from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ExtremeRecipe(str, Enum):
    OPEN_SCHEMA_HARD = "open_schema_hard"
    LONG_DISTANCE_BINDING = "long_distance_binding"
    MULTI_RECORD_BINDING = "multi_record_binding"
    COMPOSITE_HARD = "composite_hard"


@dataclass(frozen=True)
class RecipeSpec:
    recipe: ExtremeRecipe
    min_target_fields: int = 1
    min_records: int = 1
    min_evidence_sentences: int = 1
    min_sentence_distance: int = 0
    min_distractors: int = 0
    min_difficulty_factors: int = 1
    require_open_schema: bool = False
    require_retrieve: bool = False

    def eligible(self, source_records: list[dict[str, Any]], available_fields: int) -> bool:
        return len(source_records) >= self.min_records and available_fields >= self.min_target_fields


def recipe_specs(config: dict[str, Any]) -> dict[ExtremeRecipe, RecipeSpec]:
    thresholds = config.get("thresholds") or {}
    common_fields = int(thresholds.get("min_target_fields", 2))
    return {
        ExtremeRecipe.OPEN_SCHEMA_HARD: RecipeSpec(ExtremeRecipe.OPEN_SCHEMA_HARD, min_target_fields=common_fields, require_open_schema=True, require_retrieve=True),
        ExtremeRecipe.LONG_DISTANCE_BINDING: RecipeSpec(ExtremeRecipe.LONG_DISTANCE_BINDING, min_target_fields=common_fields, min_evidence_sentences=int(thresholds.get("min_evidence_sentences", 3)), min_sentence_distance=int(thresholds.get("min_sentence_distance", 2)), require_retrieve=True),
        ExtremeRecipe.MULTI_RECORD_BINDING: RecipeSpec(ExtremeRecipe.MULTI_RECORD_BINDING, min_target_fields=common_fields, min_records=int(thresholds.get("min_records", 2)), require_retrieve=True),
        ExtremeRecipe.COMPOSITE_HARD: RecipeSpec(ExtremeRecipe.COMPOSITE_HARD, min_target_fields=common_fields, min_distractors=int(thresholds.get("min_distractors", 1)), min_difficulty_factors=int(thresholds.get("composite_min_factors", 3)), require_open_schema=True, require_retrieve=True),
    }
