"""Production execution from one Fusion context to supervision objects."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from reverseie.core.contracts import (
    FusionContext,
    FusionSample,
    NegativeSample,
    TaskPair,
)
from reverseie.supervision import NegativeBuilder, PositiveBuilder


@dataclass(frozen=True)
class PostFusionResult:
    """Objects produced for one pair, context, and Fusion strategy."""

    fusion_sample: FusionSample
    competition_pair: TaskPair
    negatives: list[NegativeSample]


class PostFusionWorkflow:
    """Run Fusion, positive supervision, and negative supervision in order."""

    def __init__(
        self,
        *,
        positive_builder: PositiveBuilder | None = None,
        negative_builder: NegativeBuilder | None = None,
        selector_policy: str | None = None,
        instruction_generator: Any = None,
    ) -> None:
        self.positive_builder = positive_builder or PositiveBuilder()
        self.negative_builder = negative_builder
        if selector_policy not in {None, "full_selector", "reduced_selector", "legacy_optional"}:
            raise ValueError("SELECTION_POLICY_INVALID")
        self.selector_policy = selector_policy
        self.instruction_generator = instruction_generator

    def run(
        self,
        pair: TaskPair,
        context: FusionContext,
        strategy: Any,
    ) -> PostFusionResult:
        from reverseie.pairing.selectors.rendering import select_pair_instruction, validate_pair_selection
        if self.selector_policy not in {None, "legacy_optional"}:
            pair = select_pair_instruction(pair, context, self.selector_policy, self.instruction_generator)
        if self.selector_policy != "legacy_optional" and pair.audit_metadata.get("selection_spec") is None:
            raise ValueError("SELECTION_SPEC_REQUIRED")
        validate_pair_selection(pair, context)
        sample = strategy.generate(pair, context)
        positive = self.positive_builder.build(sample, pair)
        if self.selector_policy != "legacy_optional":
            validate_pair_selection(positive, sample.context())
            from reverseie.pairing.selectors.rendering import validate_selector_evidence
            validate_selector_evidence(positive)
        if len(context.target_records) > 1:
            positive.audit_metadata["negative_generation"] = {
                "status": "SKIPPED", "reason": "NEGATIVE_MULTI_TARGET_UNSUPPORTED"}
            return PostFusionResult(sample, positive, [])
        negative_builder = self.negative_builder or NegativeBuilder(
            value_fields=pair.selected_canonical_fields
        )
        negatives = negative_builder.build(sample, positive)
        return PostFusionResult(sample, positive, negatives)
