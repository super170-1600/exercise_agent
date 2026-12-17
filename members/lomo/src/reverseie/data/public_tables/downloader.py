"""Download, normalize and audit public structured tables from UCI.

The download path uses ``ucimlrepo`` for the datasets it can import, but is not
bound to it: metadata is read from the public UCI JSON API, the raw ``data_url``
is downloaded verbatim, and the three datasets whose ``data_url`` is absent are
handled by explicit adapters (see ``.adapters``). A dataset whose assets already
exist and pass SHA-256 verification is skipped without any network I/O.

This module never generates IE training samples, calls any LLM API, or touches
the frozen training / ODIE protocol — it only prepares raw-table input assets.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from . import adapters
from .audit import build_schema_report, ie_suitability, schema_fingerprint
from .http import download_bytes, download_to
from .models import DatasetSpec, DownloadResult, FileEntry, SourceManifest
from .normalizer import build_column_mapping, read_table_text, write_normalized_csv
from .registry import get_spec, iter_specs

PROVIDER = "UCI Machine Learning Repository"
API_DATASET_URL = "https://archive.ics.uci.edu/api/dataset"
DATASET_PAGE_URL = "https://archive.ics.uci.edu/dataset"

# License extraction is deliberately conservative: unless the dataset page
# states a license explicitly, it stays UNVERIFIED.
_LICENSE_HEADING = re.compile(r"<h1[^>]*>\s*License\s*</h1>", re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def fetch_metadata(uci_id: int) -> dict:
    """Fetch the UCI dataset metadata JSON (works for every dataset, incl. adapter ones)."""
    payload = json.loads(download_bytes(f"{API_DATASET_URL}?id={uci_id}").decode("utf-8"))
    if payload.get("status") != 200 or "data" not in payload:
        raise RuntimeError(f"UCI API error for id {uci_id}: {payload.get('statusText')}")
    return payload["data"]


def _metadata_via_ucimlrepo(uci_id: int) -> dict:
    """Fetch metadata through the recommended ``ucimlrepo`` library.

    Used for the standard (``data_url``-present) datasets. The parsed data
    frame is discarded — the raw ``data_url`` is downloaded verbatim separately
    so cell values are never reinterpreted by pandas.
    """
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:  # pragma: no cover - exercised only in a bare env
        raise RuntimeError(
            "Missing dependency: ucimlrepo. Install with: pip install ucimlrepo"
        ) from exc
    d = fetch_ucirepo(id=uci_id)
    m = d.metadata
    return {
        "name": getattr(m, "name", None),
        "repository_url": getattr(m, "repository_url", None),
        "data_url": getattr(m, "data_url", None),
        "missing_values_symbol": getattr(m, "missing_values_symbol", None),
    }


def _canonical_license(text: str) -> str:
    t = text.lower()
    if "creative commons attribution 4.0" in t or "cc by 4.0" in t:
        return "CC BY 4.0"
    if "cc by" in t:
        m = re.search(r"cc by(?:-sa|-nc|-nd|-nc-sa|-nc-nd)?(?: \d\.\d)?", t)
        return (m.group(0).strip().upper()) if m else "CC BY"
    if "public domain" in t:
        return "Public Domain"
    if "cc0" in t:
        return "CC0"
    if "odbl" in t:
        return "ODbL"
    return "UNVERIFIED"


def fetch_license(uci_id: int) -> tuple[str, str | None]:
    """Return ``(license_label, license_text)`` scraped from the dataset page."""
    html = download_bytes(f"{DATASET_PAGE_URL}/{uci_id}").decode("utf-8", "replace")
    m = _LICENSE_HEADING.search(html)
    if not m:
        return "UNVERIFIED", None
    end = html.find("<h1", m.end())
    seg = html[m.end(): end if end != -1 else m.end() + 2000]
    text = _WS_RE.sub(" ", _TAG_RE.sub(" ", seg)).strip()
    return _canonical_license(text), text[:1000] if text else None


def _manifest_files_present(dataset_dir: Path) -> str:
    """Classify existing on-disk assets: ``SKIP`` | ``CORRUPTED`` | ``INCOMPLETE``."""
    manifest = _read_json(dataset_dir / "source_manifest.json")
    normalized_csv = dataset_dir / "normalized" / "data.csv"
    if manifest is None or not normalized_csv.exists():
        return "INCOMPLETE"
    for fe in manifest.get("files", []):
        p = dataset_dir / fe["path"]
        if not p.exists():
            return "INCOMPLETE"
        if _sha256(p) != fe.get("sha256"):
            return "CORRUPTED"
    return "SKIP"


def process(spec: DatasetSpec, root: Path, force: bool = False) -> DownloadResult:
    """Download (if needed), normalize and audit a single dataset."""
    dataset_dir = root / spec.key
    raw_dir = dataset_dir / "raw"
    norm_dir = dataset_dir / "normalized"

    if not force:
        state = _manifest_files_present(dataset_dir)
        if state == "SKIP":
            manifest = _read_json(dataset_dir / "source_manifest.json") or {}
            return DownloadResult(
                spec.key,
                spec.uci_id,
                "SKIP",
                rows=manifest.get("normalized_rows"),
                columns=manifest.get("normalized_columns"),
                license=manifest.get("license"),
            )
        if state == "CORRUPTED":
            return DownloadResult(
                spec.key,
                spec.uci_id,
                "CORRUPTED",
                error="existing assets failed SHA256 verification (use --force to re-download)",
            )

    try:
        dataset_dir.mkdir(parents=True, exist_ok=True)

        if spec.adapter:
            metadata = fetch_metadata(spec.uci_id)
            result = adapters.get_adapter(spec.adapter)(spec, raw_dir)
            header, rows = result.header, result.rows
            missing = result.missing_symbols
            source_url = result.source_url or metadata.get("repository_url")
            name = result.name or metadata.get("name") or spec.name
            raw_files = result.raw_files
        else:
            metadata = _metadata_via_ucimlrepo(spec.uci_id)
            data_url = metadata.get("data_url")
            if not data_url:  # ucimlrepo could not import it; fall back to the raw API
                metadata = fetch_metadata(spec.uci_id)
                data_url = metadata.get("data_url")
            if not data_url:
                raise RuntimeError(f"dataset {spec.uci_id} has no data_url and no adapter")
            raw_csv = download_to(data_url, raw_dir / "data.csv")
            header, rows = read_table_text(raw_csv)
            missing = {""}
            symbol = metadata.get("missing_values_symbol")
            if symbol:
                missing.add(str(symbol))
            source_url = data_url
            name = metadata.get("name") or spec.name
            raw_files = [raw_csv]

        license_label, license_text = fetch_license(spec.uci_id)

        canonical_names, mapping, warnings = build_column_mapping(header)
        norm_csv = norm_dir / "data.csv"
        write_normalized_csv(norm_csv, canonical_names, rows)

        report = build_schema_report(spec.key, canonical_names, rows, mapping, missing)
        fingerprint = schema_fingerprint(canonical_names)

        files = [
            FileEntry(str(p.relative_to(dataset_dir)).replace("\\", "/"), _sha256(p), p.stat().st_size)
            for p in raw_files
        ]
        files.append(FileEntry("normalized/data.csv", _sha256(norm_csv), norm_csv.stat().st_size))

        manifest = SourceManifest(
            dataset_key=spec.key,
            dataset_name=name,
            domain=spec.domain,
            provider=PROVIDER,
            uci_id=spec.uci_id,
            source_url=source_url,
            license=license_label,
            license_text=license_text,
            downloaded_at=datetime.now(timezone.utc).isoformat(),
            raw_rows=len(rows),
            raw_columns=len(header),
            normalized_rows=len(rows),
            normalized_columns=len(canonical_names),
            recommended_sample_cap=spec.recommended_sample_cap,
            schema_fingerprint=fingerprint,
            files=files,
            column_mapping=mapping,
            warnings=warnings,
        )
        (dataset_dir / "source_manifest.json").write_text(
            json.dumps(asdict(manifest), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        report_dict = asdict(report)
        report_dict["ie_suitability"] = ie_suitability(report)
        report_dict["schema_fingerprint"] = fingerprint
        (dataset_dir / "schema_report.json").write_text(
            json.dumps(report_dict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        return DownloadResult(
            spec.key,
            spec.uci_id,
            "SUCCESS",
            rows=len(rows),
            columns=len(header),
            license=license_label,
        )
    except Exception as exc:  # noqa: BLE001 — record and continue; caller decides severity
        return DownloadResult(
            spec.key,
            spec.uci_id,
            "FAILED",
            error=str(exc),
            exception_type=type(exc).__name__,
        )


def audit_existing(root: Path, specs=None) -> dict:
    """0-network audit of the assets already on disk (used by ``--audit-only``)."""
    tables = []
    for spec in (list(specs) if specs is not None else iter_specs()):
        dataset_dir = root / spec.key
        manifest = _read_json(dataset_dir / "source_manifest.json")
        schema = _read_json(dataset_dir / "schema_report.json")
        entry = {
            "dataset_key": spec.key,
            "uci_id": spec.uci_id,
            "domain": spec.domain,
            "status": "PRESENT" if manifest else "MISSING",
        }
        if manifest:
            entry.update(
                {
                    "rows": manifest.get("normalized_rows"),
                    "columns": manifest.get("normalized_columns"),
                    "license": manifest.get("license"),
                    "schema_fingerprint": manifest.get("schema_fingerprint"),
                    "recommended_sample_cap": manifest.get("recommended_sample_cap"),
                }
            )
        if schema:
            entry["ie_suitability"] = schema.get("ie_suitability")
        tables.append(entry)

    domains = sorted({t["domain"] for t in tables})
    fingerprints = sorted({t.get("schema_fingerprint") for t in tables if t.get("schema_fingerprint")})
    return {
        "number_of_tables": sum(1 for t in tables if t["status"] == "PRESENT"),
        "number_of_domains": len(domains),
        "number_of_schema_families": len(fingerprints),
        "domains": domains,
        "tables": tables,
    }
