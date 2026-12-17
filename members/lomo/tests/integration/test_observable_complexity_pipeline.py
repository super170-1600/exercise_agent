"""External tasks work without ReverseIE identities, lineage or providers."""
import json
from pathlib import Path
import subprocess
import sys

from reverseie.complexity import IEComplexityAnalyzer, SchemaStatistics
from reverseie.dataset.exporting.complexity import sidecar_row, write_sidecar
from reverseie.dataset.exporting.observable import observable_sample
from test_observable_complexity import task


def test_external_cli_freeze_and_measure_without_provenance(tmp_path):
    rows = [{"input": "Alice is 31.", "instruction": "Extract.", "gold": {"name": "Alice", "age": 31},
             "domain": "people", "header_mode": "open"},
            {"text": "Bob is 42.", "instruction": "Extract.", "table": "| name | age |\n| --- | --- |\n| Bob | 42 |",
             "domain": "people", "category": "fixed header"}]
    source, stats, output = tmp_path / "external.jsonl", tmp_path / "schema.json", tmp_path / "out"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    original = source.read_bytes()
    cli = Path(__file__).parents[2] / "tools/measure_ie_complexity.py"
    commands = [["freeze-schema", "--input", str(source), "--output", str(stats), "--mode", "observable"],
                ["measure", "--input", str(source), "--output", str(output), "--schema-stats", str(stats), "--mode", "observable"]]
    for args in commands:
        result = subprocess.run([sys.executable, str(cli), *args], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
    assert source.read_bytes() == original
    results = [json.loads(line) for line in (output / "complexity_metrics.jsonl").read_text().splitlines()]
    assert all(r["complexity_mode"] == "observable" and r["metrics"]["C_A"] is None for r in results)
    assert all(r["metrics"]["C_O"] is not None and r["metrics"]["C_S"] is not None for r in results)
    assert all(r["audit"]["C_M"]["status"] == "not_applicable" for r in results)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["complexity_summary"]["C_E"]["available_rate"] == 1


def test_pooled_reference_and_dataset_specific_reference(tmp_path):
    # Dataset names have no influence on metric logic; reference contents are explicit.
    samples = [task(), task(gold={"name": "Alice"})]
    for name in ("ReverseIE", "ADELIE", "ODIE", "pooled"):
        stats = SchemaStatistics.build_observable(samples, source_dataset=name, source_sha256="f" * 64)
        stats.save(tmp_path / f"{name}.json")
        analyzer = IEComplexityAnalyzer(schema_stats=SchemaStatistics.load(tmp_path / f"{name}.json"))
        assert analyzer.analyze(samples[0], mode="observable").metrics.output_cardinality == 2


def test_sidecar_preserves_not_applicable_separate_from_unavailable(tmp_path):
    result = IEComplexityAnalyzer().analyze(task(), mode="observable")
    manifest = write_sidecar(tmp_path / "out", [sidecar_row("external-1", "external", result)], inputs=[])
    assert manifest["complexity_summary"]["C_M"]["not_applicable_count"] == 1
    assert manifest["complexity_summary"]["C_A"]["not_applicable_count"] == 0
