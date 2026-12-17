"""Independent sidecar export; canonical datasets and manifests stay untouched."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean, median, pstdev

from reverseie.complexity.contracts import METRIC_NAMES, VERSION, OBSERVABLE_VERSION, PRIMARY_PROFILE, PRIMARY_METRICS, ComplexityResult


def sidecar_row(sample_id: str, asset_type: str, result) -> dict:
    if not sample_id or asset_type not in {"base", "fusion", "competition", "external"}:
        raise ValueError("INVALID_COMPLEXITY_ASSET_IDENTITY")
    return {"sample_id": sample_id, "asset_type": asset_type, "complexity_version": result.version,
            "complexity_mode": "observable" if result.version == OBSERVABLE_VERSION else "provenance",
            "primary_profile": PRIMARY_PROFILE, "primary_metrics": result.primary_metrics,
            "metrics": result.metrics.to_dict(), "audit": result.to_dict()["audit"]}


def read_complexity_sidecar(path):
    """Decode old and current complete sidecars without changing their metric meaning."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                yield row, ComplexityResult.from_dict(row)


def primary_summary(rows):
    projected = []
    for row in rows:
        result = ComplexityResult.from_dict(row)
        metrics = result.all_metrics
        metrics.update(result.primary_metrics)
        audit = dict(result.audit)
        audit["C_S"] = audit.get("primary", {}).get("C_S", {
            "reason": "historical_schema_set_surprisal_only", "status": "unavailable"})
        projected.append({"metrics": metrics, "audit": audit})
    summary = summarize(projected)
    return {key: summary[key] for key in PRIMARY_METRICS}


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for code in METRIC_NAMES:
        values = [r["metrics"][code] for r in rows if r["metrics"][code] is not None]
        reasons = Counter(r["audit"][code].get("reason", "unspecified") for r in rows
                          if r["metrics"][code] is None)
        summary[code] = {"count": len(rows), "available_count": len(values),
                         "missing_count": len(rows) - len(values),
                         "available_rate": len(values) / len(rows) if rows else None,
                         "null_rate": (len(rows) - len(values)) / len(rows) if rows else None,
                         "not_applicable_count": sum(r["audit"][code].get("status") == "not_applicable" for r in rows),
                         "mean": fmean(values) if values else None,
                         "std": pstdev(values) if values else None,
                         "min": min(values) if values else None,
                         "median": median(values) if values else None,
                         "max": max(values) if values else None, "missing_reasons": dict(sorted(reasons.items()))}
    return summary


def write_sidecar(directory: str | Path, rows: list[dict], *, inputs: list[dict],
                  filename: str = "complexity_metrics.jsonl") -> dict:
    """An exclusive output directory avoids overwriting frozen assets or prior runs."""
    if Path(filename).name != filename or not filename.endswith(".jsonl"):
        raise ValueError("INVALID_SIDECAR_FILENAME")
    identities = [(r["asset_type"], r["sample_id"]) for r in rows]
    if len(set(identities)) != len(identities):
        raise ValueError("DUPLICATE_COMPLEXITY_SAMPLE_ID")
    versions = {r["complexity_version"] for r in rows}
    if len(versions) > 1 or not versions <= {VERSION, OBSERVABLE_VERSION}:
        raise ValueError("COMPLEXITY_VERSION_CONFLICT")
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows)
    version = next(iter(versions)) if versions else VERSION
    manifest = {"complexity_version": version, "sample_count": len(rows), "inputs": inputs,
                "complexity_mode": "observable" if version == OBSERVABLE_VERSION else "provenance",
                "sidecar": filename, "sidecar_sha256": sha256(text.encode("utf8")).hexdigest(),
                "complexity_summary": summarize(rows), "std_convention": "population"}
    manifest["primary_profile"] = PRIMARY_PROFILE
    manifest["primary_complexity_summary"] = primary_summary(rows)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    (root / filename).write_text(text, encoding="utf8", newline="\n")
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2,
                                                  sort_keys=True, allow_nan=False) + "\n", encoding="utf8")
    return manifest
