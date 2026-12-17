"""Offline CLI for frozen schema references and independent IE measurement sidecars."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from reverseie.complexity import IEComplexityAnalyzer, SchemaStatistics
from reverseie.complexity.analyzer import as_pair
from reverseie.dataset.exporting.complexity import sidecar_row, write_sidecar


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def descriptor(path):
    return {"path": Path(path).as_posix(), "sha256": sha256(Path(path).read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze-schema")
    freeze.add_argument("--input", required=True)
    freeze.add_argument("--output", required=True)
    freeze.add_argument("--mode", choices=["provenance", "observable"], default="provenance")
    measure = commands.add_parser("measure")
    measure.add_argument("--input", required=True)
    measure.add_argument("--output", required=True, help="New directory; existing paths are refused")
    measure.add_argument("--asset-type", choices=["auto", "base", "fusion", "competition", "external"], default="auto")
    measure.add_argument("--mode", choices=["provenance", "observable"], default="provenance")
    measure.add_argument("--schema-stats")
    measure.add_argument("--schema-bags", help="Existing frozen bag_store JSON for canonical mapping")
    measure.add_argument("--include-legacy", action="store_true", help="Print all seven legacy measurement summaries")
    measure.add_argument("--source-records", help="SourceItem JSONL: only records included in the generated document")
    args = parser.parse_args()
    raw = read_jsonl(args.input)
    if args.command == "freeze-schema":
        builder = SchemaStatistics.build_observable if args.mode == "observable" else SchemaStatistics.build
        samples = raw if args.mode == "observable" else (as_pair(r) for r in raw)
        builder(samples, source_dataset=Path(args.input).as_posix(),
                source_sha256=descriptor(args.input)["sha256"]).save(args.output)
        return
    stats = SchemaStatistics.load(args.schema_stats) if args.schema_stats else None
    sources = {}
    inputs = [descriptor(args.input)]
    if args.source_records:
        if args.mode == "observable":
            raise ValueError("OBSERVABLE_MODE_FORBIDS_SOURCE_RECORDS")
        for source in read_jsonl(args.source_records):
            if source["source_id"] in sources:
                raise ValueError("DUPLICATE_SOURCE_ID")
            sources[source["source_id"]] = source
        inputs.append(descriptor(args.source_records))
    if args.schema_stats:
        inputs.append(descriptor(args.schema_stats))
    from reverseie.augmentation.expression_pool import SchemaMapper
    mapper = SchemaMapper.from_bags(args.schema_bags) if args.schema_bags else None
    if args.schema_bags:
        inputs.append(descriptor(args.schema_bags))
    analyzer, rows = IEComplexityAnalyzer(schema_stats=stats, schema_mapper=mapper), []
    for index, row in enumerate(raw, 1):
        if args.mode == "observable":
            result = analyzer.analyze(row, mode="observable")
            # File line identity is bookkeeping, never an input to the metric.
            identity = f"line:{index}"
            kind = "external" if args.asset_type == "auto" else args.asset_type
            rows.append(sidecar_row(identity, kind, result))
            continue
        pair = as_pair(row)
        fusion = pair.audit_metadata.get("fusion", {})
        metadata = row.get("asset_metadata", {})
        kind = args.asset_type
        if kind == "auto":
            kind = metadata.get("asset_type") or ("competition" if fusion.get("context_records") else
                                                  "fusion" if fusion else "base")
        identity = metadata.get("sample_id") or fusion.get("fusion_id") or pair.task_view_id
        provenance = {"source": sources[pair.source_id]} if pair.source_id in sources else {}
        rows.append(sidecar_row(identity, kind, analyzer.analyze(pair, provenance)))
    manifest = write_sidecar(args.output, rows, inputs=inputs)
    print(json.dumps(manifest["complexity_summary"] if args.include_legacy else
                     manifest["primary_complexity_summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
