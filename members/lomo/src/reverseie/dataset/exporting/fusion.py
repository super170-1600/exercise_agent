"""File serialization for completed Fusion experiments."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from reverseie.dataset.exporting import DataAssetExporter, serialize_jsonl
from reverseie.dataset.exporting.ownership import OutputOwnership
from .transaction import ExportPlan, commit_export

if TYPE_CHECKING:
    from reverseie.augmentation.fusion.experiment import FusionExperimentResult


from reverseie.augmentation.fusion.modes import GROUP_MODES, group_filename

OUTPUT_NAMES = (
    *(group_filename(name) for name in GROUP_MODES),
    "fusion_rejections.json", "fusion_report.json", "fusion_text_pool.jsonl",
    "fusion_negative_pairs.jsonl",
)


def check_output_directory(output_dir: str | Path, *, overwrite=False) -> None:
    ownership = OutputOwnership(output_dir, "fusion_export_manifest.json", OUTPUT_NAMES)
    ownership.preflight(overwrite=overwrite)
    DataAssetExporter(Path(output_dir) / "generated", overwrite=overwrite).preflight()


def export_experiment(result: FusionExperimentResult, output_dir: str | Path, *, overwrite=False) -> None:
    """Stage canonical and legacy artifacts together and commit with rollback."""
    check_output_directory(output_dir, overwrite=overwrite)
    from reverseie.augmentation.fusion.reporting import fusion_statistics
    statistics = fusion_statistics(
        [p for name, group in result.groups.items() if name != "baseline" for p in group],
        [row for group in result.rejections.values() for row in group])
    result.report["fusion_statistics"] = statistics
    samples = {
        "fusion_text_pool.jsonl": result.pool,
        "fusion_negative_pairs.jsonl": result.negatives,
        **{group_filename(name): group for name, group in result.groups.items()},
    }
    # Group names are an internal contract, never arbitrary filesystem paths.
    if set(samples) - set(OUTPUT_NAMES):
        raise ValueError("FUSION_EXPORT_GROUP_INVALID")
    contents = {
        name: serialize_jsonl(
            (item.to_dict() for item in items), sort_keys=False
        )
        for name, items in samples.items()
    }
    contents.update({
        "fusion_rejections.json": json.dumps(
            result.rejections, ensure_ascii=False, indent=2
        ),
        "fusion_report.json": json.dumps(
            result.report, ensure_ascii=False, indent=2
        ),
    })
    output = Path(output_dir)
    ownership = OutputOwnership(output, "fusion_export_manifest.json", OUTPUT_NAMES)
    assets = DataAssetExporter(output / "generated", overwrite=overwrite)
    assets.plan("base", result.groups.get("baseline", ()))
    competition_pairs = [
        pair
        for name, group in result.groups.items()
        if name != "baseline"
        for pair in group
    ]
    assets.plan("competition", competition_pairs)
    canonical = assets.plan("negative", result.negatives)
    canonical.manifest["fusion_statistics"] = statistics

    legacy = ExportPlan(ownership, contents, {"files": list(contents), "fusion_statistics": statistics}, overwrite=overwrite)
    commit_export([canonical, legacy])
