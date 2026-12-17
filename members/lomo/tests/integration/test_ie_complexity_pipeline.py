"""Production contract and renderer integration for IE measurement."""
from copy import deepcopy

import pytest

from reverseie.augmentation.fusion import StructuredCodeFusion
from reverseie.complexity import IEComplexityAnalyzer
from reverseie.dataset.exporting.reading import encode_asset, decode_asset
from reverseie.supervision import PositiveBuilder
from test_multitarget_fusion import task


@pytest.mark.parametrize("n,m", [(1, 2), (2, 0), (2, 1), (3, 1)])
def test_production_atomic_tracking_and_asset_roundtrip(n, m):
    pair, context, _ = task(n, m)
    before = deepcopy(pair.to_dict())
    sample = StructuredCodeFusion().generate(pair, context)
    positive = PositiveBuilder().build(sample, pair)
    analyzer = IEComplexityAnalyzer()
    result = analyzer.analyze(sample, {"base_pair": pair})
    encoded = encode_asset(positive, "competition")
    assert analyzer.analyze(decode_asset(encoded)) == result
    assert pair.to_dict() == before
    assert result.metrics.evidence_dispersion is not None
    assert result.metrics.evidence_distance is not None
    assert result.metrics.record_mixing is not None
    assert result.audit["C_Q"]["candidate_record_count"] == n + m
    assert result.audit["C_Q"]["target_record_count"] == n
    assert result.metrics.schema_uncertainty == 0
    if not m:
        assert result.metrics.target_selection == 0


def test_untracked_legacy_fusion_does_not_invent_atomic_provenance():
    pair, context, _ = task(2, 1)
    positive = StructuredCodeFusion().fuse(pair, context)
    positive.audit_metadata["fusion"].pop("atomic_evidence")
    result = IEComplexityAnalyzer().analyze(positive)
    assert result.metrics.record_mixing is None
    assert result.audit["C_M"]["reason"] == "missing_record_provenance"


def test_fusion_requires_bound_gold_parent():
    pair, context, _ = task(2, 1)
    sample = StructuredCodeFusion().generate(pair, context)
    with pytest.raises(ValueError, match="FUSION_BASE_PAIR_REQUIRED"):
        IEComplexityAnalyzer().analyze(sample)


def test_offline_cli_keeps_input_bytes_and_freezes_reference(tmp_path):
    import json
    from pathlib import Path
    import subprocess
    import sys
    from test_ie_complexity import pair
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps(pair().to_dict()) + "\n", encoding="utf8")
    before = source.read_bytes()
    script = Path(__file__).parents[2] / "tools/measure_ie_complexity.py"
    stats, out = tmp_path / "stats.json", tmp_path / "out"
    for args in (["freeze-schema", "--input", str(source), "--output", str(stats)],
                 ["measure", "--input", str(source), "--output", str(out), "--schema-stats", str(stats)]):
        result = subprocess.run([sys.executable, str(script), *args], text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
    assert source.read_bytes() == before
    row = json.loads((out / "complexity_metrics.jsonl").read_text())
    assert row["sample_id"] == "p" and row["metrics"]["C_S"] == 0


def test_invalid_canonical_identity_is_not_hidden_by_adapter():
    pair, context, _ = task(1, 1)
    positive = StructuredCodeFusion().fuse(pair, context)
    encoded = encode_asset(positive, "competition")
    encoded["asset_metadata"]["sample_id"] = "bad"
    with pytest.raises(ValueError, match="DATA_ASSET_ID_CONFLICT"):
        IEComplexityAnalyzer().analyze(encoded)


def test_incomplete_atomic_provenance_is_unavailable():
    pair, context, _ = task(2, 1)
    positive = StructuredCodeFusion().fuse(pair, context)
    positive.audit_metadata["fusion"]["atomic_evidence"]["facts"].pop()
    result = IEComplexityAnalyzer().analyze(positive)
    assert result.metrics.record_mixing is None
    assert result.metrics.evidence_distance is None
    assert result.audit["C_M"]["reason"] == "incomplete_atomic_fact_provenance"
