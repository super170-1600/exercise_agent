"""External fixtures are intentionally absent from the public package."""
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]


def pytest_collection_modifyitems(items):
    for item in items:
        name = item.originalname if isinstance(item, pytest.Function) else item.name
        files = []
        if hasattr(item.module, "DATA_PATH") and item.path.stem.startswith(
            ("test_fewrel_", "test_maven_", "test_online_retail_")
        ):
            files = [item.module.DATA_PATH]
        elif name == "test_old_canonical_fixture_is_readable":
            files = ["tests/fixtures/framework_regression_baseline/generated/base/train_pairs.jsonl"]
        elif name == "test_maintained_retest_sources_resolve":
            table = {"stock_fundamentals": "legacy_us_stock_fundamentals", "government_finance": "us_state_finance"}[item.callspec.params["domain"]]
            files = [f"data/source/tables/legacy/{table}_200.csv"]
        elif name in ("test_real_source_fields_and_coverage", "test_source_column_gate_rejects_fictional_column"):
            registry = json.loads((ROOT / "configs/augmentation/schema_expression_registry.json").read_text(encoding="utf8"))
            files = [d["source_table"] for d in registry["domains"].values()]
        for path in files:
            if not (ROOT / path).is_file():
                item.add_marker(pytest.mark.skip(reason=f"External fixture not supplied: {path}"))
                break
