import json
from pathlib import Path
import subprocess
import sys

from reverseie.augmentation.expression_pool import SchemaExpressionRegistry
from reverseie.augmentation.registry_canonicalization import RegistryCanonicalizationController
from reverseie.dataset.exporting.reading import positive_task_pair
from reverseie.dataset.exporting.schema_registry import decode_schema_registry_sample


def test_registry_runner_source_gate_persistence_and_replay(tmp_path):
    root = Path(__file__).resolve().parents[2]
    source = tmp_path / "source.csv"
    source.write_text("units\n25\n", encoding="utf8")
    config = tmp_path / "sources.json"
    config.write_text(json.dumps({"datasets": [{"domain": "affordable_housing", "path": str(source),
        "field_map": {"unit_count": "units"}}]}), encoding="utf8")
    raw = json.loads((root / "configs/augmentation/schema_expression_registry.json").read_text(encoding="utf8"))
    entry = raw["domains"]["affordable_housing"]["fields"]["unit_count"]
    registry_file = tmp_path / "registry.json"
    registry_file.write_text(json.dumps({"version": raw["version"], "source_config": str(config),
        "domains": {"affordable_housing": {"source_table": str(source), "fields": {"unit_count": entry}}}}), encoding="utf8")
    row = {"task_view_id": "test", "group_id": "g", "source_id": "s", "domain": "affordable_housing",
        "language": "en", "instruction_language": "en", "canonical_text": "The building contains 25 units.",
        "header_type": "open_header", "selected_canonical_fields": ["unit_count"],
        "surface_schema": {"unit_count": "unit_count"}, "instruction": "Extract relevant information.",
        "serializer": "direct_json_object", "gold_answer": {"unit_count": 25},
        "gold_lineage": [{"canonical_field": "unit_count", "value": 25, "record_key": "r", "evidence": "25 units"}]}
    base = tmp_path / "base.jsonl"
    base.write_text(json.dumps(row) + "\n", encoding="utf8")
    initial = {p: p.read_bytes() for p in (source, config, registry_file, base)}
    outputs = []
    for name in ("first", "replay"):
        output = tmp_path / name
        subprocess.run([sys.executable, str(root / "experiments/scripts/complexity/run_registry_smoke.py"),
            "--base", str(base), "--registry", str(registry_file), "--output", str(output)],
            cwd=root, check=True, capture_output=True)
        outputs.append(output)
    for path, content in initial.items():
        assert path.read_bytes() == content
    for filename in ("schema_augmented_pairs.jsonl", "rejected_pairs.jsonl", "audit.json", "examples.md"):
        assert (outputs[0] / filename).read_bytes() == (outputs[1] / filename).read_bytes()
    rows = [decode_schema_registry_sample(json.loads(x)) for x in (outputs[0] / "schema_augmented_pairs.jsonl").read_text().splitlines()]
    c = RegistryCanonicalizationController(SchemaExpressionRegistry.load(registry_file))
    c.validate_triplet(positive_task_pair(row), rows)
    assert len(rows) == 3
    assert json.loads((outputs[0] / "audit.json").read_text())["status"] == "NOT READY"
    # Exclusive run directories must never overwrite an earlier smoke.
    proc = subprocess.run([sys.executable, str(root / "experiments/scripts/complexity/run_registry_smoke.py"),
        "--base", str(base), "--registry", str(registry_file), "--output", str(outputs[0])],
        cwd=root, capture_output=True)
    assert proc.returncode != 0
