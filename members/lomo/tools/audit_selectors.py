"""Read existing Fusion candidates and emit diagnostics, never training payloads."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import fields
import hashlib
import json
from pathlib import Path

from reverseie.core.contracts import FusionContext, TaskPair
from reverseie.pairing.selectors.rendering import select_pair_instruction


def audit(directory: Path):
    paths = [directory / "baseline_pairs.jsonl", directory / "fusion_text_pool.jsonl"]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    base, samples = [[json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()] for p in paths]
    by_id = {}
    for sample in samples:
        by_id.setdefault(sample["base_task_view_id"], sample)
    counts = Counter({k: 0 for k in (
        "original_selector_field_count", "exposed_selector_field_count", "full_selector_count",
        "reduced_selector_count", "fallback_count", "ambiguous_candidate_count",
        "invalid_pair_count",
    )})
    results = []
    for raw in base:
        pair = TaskPair(**{k: v for k, v in raw.items() if k in {f.name for f in fields(TaskPair)}})
        sample = by_id[pair.task_view_id]
        lineage = sample["source_lineage"]
        context = FusionContext(lineage["target_records"], lineage["context_records"],
                                tuple(sample["selected_fields"]), sample["fusion_scenario"], lineage["provenance"])
        original = pair.audit_metadata["task_spec"]["target_selector"]
        counts["original_selector_field_count"] += len(original)
        try:
            selected = select_pair_instruction(pair, context)
        except ValueError as exc:
            counts["invalid_pair_count"] += 1
            results.append({"task_view_id": pair.task_view_id, "error": str(exc)})
            continue
        selection = selected.audit_metadata["selection_spec"]
        counts["exposed_selector_field_count"] += len(selection["constraints"])
        counts[selection["policy"] + "_count"] += 1
        counts["fallback_count"] += bool(selection["metadata"].get("fallback_reason"))
        counts["ambiguous_candidate_count"] += selection["metadata"].get("ambiguous_candidate_count", 0)
        assert selected.gold_answer == pair.gold_answer
        assert selected.gold_lineage == pair.gold_lineage
        assert selected.audit_metadata["task_spec"] == pair.audit_metadata["task_spec"]
        results.append({"task_view_id": pair.task_view_id, "original_target_selector": original,
                        "selection_spec": selection, "generated_instruction": selected.instruction,
                        "matched_target_count": 1})
    assert hashes == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return {"pair_count": len(base), "counts": dict(counts), "input_sha256": hashes,
            "policy": "reduced_selector", "generation": "offline_template_fallback",
            "ambiguous_candidate_count_definition": "Number of rejected candidate constraint subsets (not source rows).",
            "examples": results[:10], "pairs": results}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.input_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"pair_count": report["pair_count"], **report["counts"]}, indent=2))


if __name__ == "__main__":
    main()
