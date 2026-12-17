"""Compare fusion arms without modifying or selecting the base training dataset."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from reverseie.application import PostFusionWorkflow
from reverseie.core.contracts import (
    FusionContext,
    FusionSample,
    NegativeSample,
    TaskPair,
)

if TYPE_CHECKING:
    from reverseie.supervision import NegativeBuilder

from reverseie.dataset.exporting.fusion import check_output_directory, export_experiment
from .modes import normalize_llm_mode
from .llm_fusion import LLMFusion
from .structured_fusion import StructuredCodeFusion


METRICS = ("ie_accuracy", "content_score", "schema_score", "robustness")


Evaluator = Callable[[str, list[TaskPair]], dict[str, float | None]]


@dataclass
class FusionExperimentResult:
    """In-memory artifacts; execution has no experiment-file side effects."""

    groups: dict[str, list[TaskPair]]
    pool: list[FusionSample]
    negatives: list[NegativeSample]
    rejections: dict[str, list[dict[str, str]]]
    report: dict[str, Any]


def execute_fusion_experiment(
    pairs: Sequence[TaskPair],
    contexts: Mapping[str, FusionContext],
    *,
    llm=None,
    evaluator: Evaluator | None = None,
    negative_builder: NegativeBuilder | None = None,
    random_seed: int = 0,
    selector_policy: str | None = None,
    llm_rendering_modes: Sequence[str] | None = None,
) -> FusionExperimentResult:
    """Construct and evaluate active methods against the same base pairs.

    Context keys must exactly match supplied pair IDs. Evaluators receive
    independent copies of the common accepted subset, in base-pair order.
    Validation failures reject a pair; unexpected programming errors propagate.
    """
    if llm_rendering_modes is not None:
        for mode in llm_rendering_modes:
            normalize_llm_mode(mode)
    ids = [pair.task_view_id for pair in pairs]
    if len(set(ids)) != len(ids):
        raise ValueError("FUSION_BASE_PAIR_IDS_NOT_UNIQUE")
    eligible = list(pairs)
    if {p.task_view_id for p in eligible} != set(contexts):
        raise ValueError("FUSION_CONTEXTS_MUST_MATCH_BASE_PAIRS")
    methods = {
        "structured_code": StructuredCodeFusion(random_seed=random_seed)
    }
    if llm is not None:
        if llm_rendering_modes is None:
            methods["llm"] = LLMFusion(llm, random_seed=random_seed)
        else:
            for mode in llm_rendering_modes:
                methods[mode] = LLMFusion(
                    llm, random_seed=random_seed, rendering_mode=normalize_llm_mode(mode))
    pool, negatives = [], []
    workflow = PostFusionWorkflow(negative_builder=negative_builder, selector_policy=selector_policy)
    groups, rejected = {"baseline": list(pairs)}, {}
    for name, method in methods.items():
        groups[name], rejected[name] = [], []
        for pair in eligible:
            try:
                generated = workflow.run(
                    pair, contexts[pair.task_view_id], method
                )
                pool.append(generated.fusion_sample)
                groups[name].append(generated.competition_pair)
                negatives.extend(generated.negatives)
            except (ValueError, RuntimeError) as exc:
                rejected[name].append({"base_task_view_id": pair.task_view_id, "reason": str(exc)})
    common = set(ids)
    for group in groups.values():
        common &= {pair.task_view_id for pair in group}
    report = {"base_count": len(pairs), "common_pair_ids": [key for key in ids if key in common],
              "groups": {}, "selection_performed": False,
              "excluded_multi_target_ids": [],
              "fusion_sample_count": len(pool), "negative_count": len(negatives),
              "negative_strategy_counts": dict(Counter(n.strategy for n in negatives))}
    for name, group in groups.items():
        aligned = [pair for pair in group if pair.task_view_id in common]
        metrics = {key: None for key in METRICS}
        if evaluator is not None:
            supplied = evaluator(name, deepcopy(aligned))
            if not isinstance(supplied, dict) or set(supplied) != set(METRICS):
                raise ValueError("FUSION_EVALUATOR_METRICS_INVALID")
            metrics.update(supplied)
        report["groups"][name] = {"status": "completed", "accepted": len(group),
                                 "rejected": len(rejected.get(name, [])),
                                 "evaluation_count": len(aligned),
                                 "metrics_status": "measured" if evaluator else "not_evaluated",
                                 "metrics": metrics}
    if llm is None:
        report["groups"]["llm"] = {"status": "not_run", "reason": "LLM_NOT_CONFIGURED",
                                  "metrics": {key: None for key in METRICS}}
    return FusionExperimentResult(groups, pool, negatives, rejected, report)


def run_fusion_experiment(
    pairs: Sequence[TaskPair],
    contexts: Mapping[str, FusionContext],
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    llm=None,
    evaluator: Evaluator | None = None,
    negative_builder: NegativeBuilder | None = None,
    random_seed: int = 0,
    selector_policy: str | None = None,
    llm_rendering_modes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compatibility facade: validate destination, execute, then export.

    No artifacts are written when generation setup or evaluation raises.
    Existing experiment outputs require explicit manifest-scoped overwrite.
    """
    check_output_directory(output_dir, overwrite=overwrite)
    result = execute_fusion_experiment(
        pairs, contexts, llm=llm, evaluator=evaluator,
        negative_builder=negative_builder, random_seed=random_seed,
        selector_policy=selector_policy, llm_rendering_modes=llm_rendering_modes,
    )
    export_experiment(result, output_dir, overwrite=overwrite)
    return result.report
