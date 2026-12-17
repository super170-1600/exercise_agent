"""Explicit adapter for historical bare calibration files and canonical assets.

Legacy bare files keep their historical schema. Canonical files always use the
formal decoder, domain contracts, and manifest-scoped exporter.
"""
import json
import os
import tempfile
from pathlib import Path
from reverseie.core.contracts import NegativeSample, CalibratedNegativeSample
from .reading import read_assets, replace_asset_payload
from .assets import DataAssetExporter


def calibrate_file(engine, input_path, output_dir, *, overwrite=False):
    source = Path(input_path)
    # Format discrimination belongs to this boundary, never to scoring logic.
    with source.open(encoding="utf-8") as stream:
        first = next((line for line in stream if line.strip()), None)
    if first is None or "asset_metadata" not in json.loads(first):
        return _legacy_calibrate_file(engine, input_path, output_dir)
    assets = read_assets(source)
    if any(not isinstance(asset.payload, NegativeSample) for asset in assets):
        raise ValueError("DATA_ASSET_CALIBRATION_REQUIRES_NEGATIVE")
    exporter = DataAssetExporter(Path(output_dir) / "generated", overwrite=overwrite)
    exporter.preflight()
    from reverseie.evaluation.report import CalibrationReport
    report = CalibrationReport()
    results = []
    for asset in assets:
        calibrated = engine.calibrate_sample(asset.payload)
        results.append(replace_asset_payload(asset, calibrated))
        report.add(calibrated.to_dict())
    exporter.export("calibrated_negative", results)
    return {**report.to_dict(), "config": engine.config.to_dict(), "input_path": str(source.resolve())}


def _legacy_calibrate_file(engine, input_path, output_dir):
    source, directory = Path(input_path).resolve(), Path(output_dir).resolve()
    output = directory / "negative_calibrated.jsonl"
    report_path = directory / "negative_calibration_report.json"
    if source in (output, report_path):
        raise ValueError("Calibration must not overwrite its input")
    directory.mkdir(parents=True, exist_ok=True)
    from reverseie.evaluation.report import CalibrationReport
    report = CalibrationReport()
    staging = []
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as handle:
            staging.append(Path(handle.name))
            with source.open(encoding="utf-8") as incoming:
                for number, line in enumerate(incoming, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        if isinstance(row, dict) and "asset_metadata" in row:
                            raise ValueError("DATA_ASSET_MIXED_FORMAT")
                        calibrated = engine.calibrate(row)
                    except (ValueError, TypeError, KeyError) as exc:
                        raise ValueError(f"{source}:{number}: {exc}") from exc
                    handle.write(json.dumps(calibrated, ensure_ascii=False, allow_nan=False) + "\n")
                    report.add(calibrated)
        summary = {**report.to_dict(), "config": engine.config.to_dict(), "input_path": str(source)}
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as handle:
            staging.append(Path(handle.name))
            json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(staging[0], output)
        os.replace(staging[1], report_path)
        return summary
    finally:
        for path in staging:
            path.unlink(missing_ok=True)
