import json

from reverseie.augmentation.fusion import StructuredCodeFusion, build_fusion_task
from reverseie.augmentation.fusion.experiment import run_fusion_experiment
from test_multitarget_fusion import parents


def test_mixed_cardinality_production_export_manifest(tmp_path):
    base, table = parents()
    pairs, contexts = [], {}
    for n in (1, 2, 3):
        pair, context = build_fusion_task(base, table, {"target_count": n, "competition_count": 1}, random_seed=n)
        pairs.append(pair)
        contexts[pair.task_view_id] = context
    report = run_fusion_experiment(pairs, contexts, tmp_path, selector_policy="full_selector")
    assert report["groups"]["structured_code"]["accepted"] == 3
    assert report["excluded_multi_target_ids"] == []
    stats = report["fusion_statistics"]
    assert stats["attempted"] == stats["accepted"] == 3
    assert stats["target_count_distribution"] == {"1": 1, "2": 1, "3": 1}
    assert stats["pair_type_counts"] == {"single_target": 1, "multi_target": 2}
    for filename in ("generated/manifest.json", "fusion_export_manifest.json"):
        manifest = json.loads((tmp_path / filename).read_text())
        assert manifest["fusion_statistics"] == stats
    rows = [json.loads(line) for line in (tmp_path / "generated/competition/competition_pairs.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    for row in rows:
        audit = row["audit_metadata"]["fusion"]
        assert len(audit["target_record_keys"]) == audit["target_count"]
        assert len(audit["distractor_record_keys"]) == audit["distractor_count"] == 1
        assert len(audit["parent_base_ids"]) == audit["target_count"]
