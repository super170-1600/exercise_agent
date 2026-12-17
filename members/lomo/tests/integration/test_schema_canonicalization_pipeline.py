"""Offline runner, persisted QC and seed replay without depending on local Base files."""
import json
from pathlib import Path
import subprocess
import sys

from reverseie.augmentation.expression_pool import SchemaMapper
from reverseie.augmentation.schema_canonicalization import SchemaAugmentedPair, SchemaCanonicalizationController
from reverseie.dataset.exporting.reading import positive_task_pair


def test_schema_smoke_cli_roundtrip_and_replay(tmp_path):
    root = Path(__file__).resolve().parents[2]
    rows = []
    for index in range(40):
        rows.append({"task_view_id": f"p{index}", "group_id": "g", "source_id": "s", "domain": "air",
            "language": "en", "instruction_language": "en", "canonical_text": f"The temperature was {index}.",
            "header_type": "open_header", "selected_canonical_fields": ["temperature_c"],
            "surface_schema": {"temperature_c": "temperature_c"}, "instruction": "Extract relevant information.",
            "serializer": "direct_json_object", "gold_answer": {"temperature_c": index},
            "gold_lineage": [{"canonical_field": "temperature_c", "record_key": "r", "value": index,
                              "evidence": f"temperature was {index}"}]})
    base = tmp_path / "base.jsonl"
    base.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    rules = json.loads((root / "configs/augmentation/schema_canonicalization_smoke.json").read_text())
    rules["temperature_c"]["low"] = ["Temperature"]
    rule_path = tmp_path / "rules.json"
    rule_path.write_text(json.dumps(rules), encoding="utf8")
    before = base.read_bytes()
    outputs = []
    for run in ("first", "second"):
        output = tmp_path / run
        subprocess.run([sys.executable, str(root / "experiments/scripts/complexity/run_schema_canonicalization_smoke.py"),
                        "--base", str(base), "--rules", str(rule_path), "--output", str(output)], cwd=root, check=True, capture_output=True)
        outputs.append(output)
    assert base.read_bytes() == before
    for name in ("schema_augmented_pairs.jsonl", "rejected_pairs.jsonl", "audit.json", "examples.md"):
        assert (outputs[0] / name).read_bytes() == (outputs[1] / name).read_bytes()
    audit = json.loads((outputs[0] / "audit.json").read_text())
    assert audit["PASS"] == 30
    assert audit["status"] == "NOT READY"  # One domain/field is not the requested coverage.
    assert audit["difficulty"] == {"low": 10, "mid": 10, "high": 10}
    assert audit["augmentation_mode"] == {"explicit_paraphrase": 15, "open_schema": 15}
    parents = {r["task_view_id"]: positive_task_pair(r) for r in rows}
    controller = SchemaCanonicalizationController(SchemaMapper.from_bags(root / "configs/bags/bag_store_expanded.json"),
        rules)
    for line in (outputs[0] / "schema_augmented_pairs.jsonl").read_text().splitlines():
        result = SchemaAugmentedPair(**json.loads(line))
        controller.validate(parents[result.parent_id], result)
