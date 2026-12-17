"""Unit tests for the public-table ingestion pipeline.

These tests exercise the registry, normalizer, manifest, resume, corruption and
audit-only behaviour. All network access is faked at the module boundary so the
tests are deterministic and never hit UCI.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reverseie.data.public_tables import adapters, downloader, registry
from reverseie.data.public_tables.audit import (
    build_schema_report,
    ie_suitability,
    schema_fingerprint,
)
from reverseie.data.public_tables.models import DatasetSpec
from reverseie.data.public_tables.normalizer import (
    build_column_mapping,
    canonical_column,
    normalize_table,
    read_table_text,
)

FAKE_CSV = "id,name,score\n1,alice,9.5\n2,bob,7\n3,,8\n"


def _fake_metadata(uci_id: int) -> dict:
    return {
        "name": "Fake Dataset",
        "repository_url": f"https://archive.ics.uci.edu/dataset/{uci_id}/fake",
        "data_url": f"https://archive.ics.uci.edu/static/public/{uci_id}/data.csv",
        "missing_values_symbol": None,
    }


def _fake_download_to(url: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(FAKE_CSV, encoding="utf-8")
    return path


def _fake_license(uci_id: int) -> tuple[str, str | None]:
    return "CC BY 4.0", "This dataset is licensed under CC BY 4.0."


@pytest.fixture
def fake_standard_env(monkeypatch):
    """Route the standard download path to local fakes (no network)."""
    _apply_fakes(monkeypatch)


def _apply_fakes(monkeypatch):
    monkeypatch.setattr(downloader, "_metadata_via_ucimlrepo", _fake_metadata)
    monkeypatch.setattr(downloader, "fetch_metadata", _fake_metadata)
    monkeypatch.setattr(downloader, "fetch_license", _fake_license)
    monkeypatch.setattr(downloader, "download_to", _fake_download_to)


def _block_network(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("network I/O during a 0-network test")

    for name in ("download_to", "download_bytes", "_metadata_via_ucimlrepo", "fetch_metadata", "fetch_license"):
        monkeypatch.setattr(downloader, name, boom)


def _fake_spec(key: str = "fake") -> DatasetSpec:
    return DatasetSpec(key=key, uci_id=999, domain="test", name="Fake Dataset")


# --- Registry -----------------------------------------------------------------


def test_registry_keys_unique_domains_and_ids():
    specs = registry.iter_specs()
    assert len(specs) == 12
    assert len({s.key for s in specs}) == len(specs)
    assert {s.uci_id for s in specs} == {697, 307, 601, 501, 492, 560, 477, 10, 222, 327, 553, 294}
    for s in specs:
        assert isinstance(s.uci_id, int) and s.uci_id > 0
        assert s.domain and s.domain.strip()
        assert s.key


def test_registry_adapter_names_exist():
    for s in registry.iter_specs():
        if s.adapter is not None:
            assert s.adapter in adapters.ADAPTERS


def test_get_spec_unknown_raises():
    with pytest.raises(KeyError):
        registry.get_spec("does_not_exist")


# --- Normalizer ---------------------------------------------------------------


def test_canonical_column_rules():
    assert canonical_column("PM2.5") == "pm2_5"
    assert canonical_column("Price (USD)") == "price_usd"
    assert canonical_column("  Spaced  Name__X  ") == "spaced_name_x"
    assert canonical_column("2nd Value") == "col_2nd_value"
    assert canonical_column("Temperature (K)") == "temperature_k"
    assert canonical_column("") == "column"


def test_dup_column_conflict_suffix_and_warning():
    names, mapping, warnings = build_column_mapping(["Value", "value", "value"])
    assert names == ["value", "value_2", "value_3"]
    assert len(warnings) == 2
    assert mapping[2]["canonical_column"] == "value_3"


def test_normalize_preserves_values_and_no_index(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text("A,B\n1,hello\n,\n3,NaN\n", encoding="utf-8")
    out = tmp_path / "norm.csv"
    names, mapping, warnings, nrows = normalize_table(raw, out)
    assert names == ["a", "b"]
    assert nrows == 3
    header, rows = read_table_text(out)
    assert header == ["a", "b"]  # no index column added
    assert rows[1] == ["", ""]  # missing values untouched
    assert rows[2] == ["3", "NaN"]  # literal "NaN" preserved, not imputed


# --- Audit --------------------------------------------------------------------


def test_schema_fingerprint_is_stable_and_order_independent():
    a = schema_fingerprint(["b", "a", "c"])
    b = schema_fingerprint(["c", "a", "b"])
    assert a == b
    assert a != schema_fingerprint(["a", "b", "d"])


def test_build_schema_report_and_suitability():
    header = ["id", "name", "score"]
    rows = [["1", "alice", "9.5"], ["2", "bob", "7"], ["3", "", "8"]]
    names, mapping, _ = build_column_mapping(header)
    report = build_schema_report("fake", names, rows, mapping, {""})
    assert report.rows == 3
    assert report.columns == 3
    assert report.numeric_columns == ["id", "score"]
    assert "name" in report.categorical_columns
    assert "id" in report.candidate_identifier_columns
    suit = ie_suitability(report)
    assert set(suit) == {"good_for_base", "good_for_multirow", "good_for_competition", "good_for_open_header"}


# --- Manifest / resume / corruption / audit-only ------------------------------


def test_manifest_sha256_rows_cols_source(fake_standard_env, tmp_path):
    spec = _fake_spec()
    res = downloader.process(spec, tmp_path)
    assert res.status == "SUCCESS"
    assert res.rows == 3
    assert res.columns == 3

    manifest = json.loads((tmp_path / "fake" / "source_manifest.json").read_text(encoding="utf-8"))
    assert manifest["raw_rows"] == 3
    assert manifest["normalized_rows"] == 3
    assert manifest["raw_columns"] == 3
    assert manifest["normalized_columns"] == 3
    assert manifest["license"] == "CC BY 4.0"
    assert manifest["provider"] == "UCI Machine Learning Repository"
    assert manifest["uci_id"] == 999
    assert manifest["source_url"].endswith("/data.csv")
    assert manifest["schema_fingerprint"]

    for fe in manifest["files"]:
        p = tmp_path / "fake" / fe["path"]
        assert p.exists()
        assert downloader._sha256(p) == fe["sha256"]

    schema = json.loads((tmp_path / "fake" / "schema_report.json").read_text(encoding="utf-8"))
    assert schema["dataset_key"] == "fake"
    assert schema["rows"] == 3
    assert "ie_suitability" in schema


def test_resume_skip_no_network(fake_standard_env, tmp_path, monkeypatch):
    spec = _fake_spec()
    downloader.process(spec, tmp_path)  # first run populates assets

    _block_network(monkeypatch)
    res = downloader.process(spec, tmp_path)
    assert res.status == "SKIP"
    assert res.rows == 3
    assert res.license == "CC BY 4.0"


def test_corruption_sha_mismatch_then_force(fake_standard_env, tmp_path, monkeypatch):
    spec = _fake_spec()
    downloader.process(spec, tmp_path)

    norm = tmp_path / "fake" / "normalized" / "data.csv"
    norm.write_text("id,name,score\n1,alice,9.5\n2,bob,TAMPERED\n", encoding="utf-8")

    _block_network(monkeypatch)
    res = downloader.process(spec, tmp_path)
    assert res.status == "CORRUPTED"  # detected locally, no re-download

    # only --force re-downloads and repairs
    _apply_fakes(monkeypatch)
    res2 = downloader.process(spec, tmp_path, force=True)
    assert res2.status == "SUCCESS"
    assert (tmp_path / "fake" / "normalized" / "data.csv").read_text(encoding="utf-8").endswith("3,,8\n")


def test_audit_only_no_network(fake_standard_env, tmp_path, monkeypatch):
    spec = _fake_spec()
    downloader.process(spec, tmp_path)

    _block_network(monkeypatch)
    audit = downloader.audit_existing(tmp_path, specs=[spec])
    assert audit["number_of_tables"] == 1
    assert audit["number_of_domains"] == 1
    assert audit["number_of_schema_families"] == 1
    assert audit["tables"][0]["status"] == "PRESENT"


def test_missing_ucimlrepo_dependency_error(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "ucimlrepo":
            raise ImportError("No module named ucimlrepo")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="Missing dependency: ucimlrepo"):
        downloader._metadata_via_ucimlrepo(697)
