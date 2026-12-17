import json
from pathlib import Path
import subprocess
import sys


def test_cli_default_primary_and_opt_in_legacy(tmp_path):
    src = tmp_path / "samples.jsonl"
    src.write_text(json.dumps({"input": "unit_count is 20", "instruction": "Extract unit_count.",
                               "gold": {"unit_count": 20}, "domain": "housing", "header_mode": "fixed"}) + "\n", encoding="utf8")
    bags = tmp_path / "bags.json"
    bags.write_text(json.dumps({"unit_count": {"expressions": ["number of units"]}}), encoding="utf8")
    script = Path(__file__).parents[2] / "tools/measure_ie_complexity.py"
    for extra, name, count in [([], "primary", 2), (["--include-legacy"], "legacy", 7)]:
        out = subprocess.run([sys.executable, str(script), "measure", "--mode", "observable", "--input", str(src),
                              "--output", str(tmp_path / name), "--schema-bags", str(bags), *extra], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        assert len(json.loads(out.stdout)) == count
        row = json.loads((tmp_path / name / "complexity_metrics.jsonl").read_text())
        assert len(row["metrics"]) == 7
        assert row["primary_metrics"] == {"C_A": None, "C_S": 0}
