from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from reverseie.data.diversity import (
    contribution_report,
    cross_split_duplicate_summary,
    duplicate_summary,
    task_structure_fingerprint,
)
from .assets import DataAssetExporter, serialize_jsonl
from .ownership import OutputOwnership
from .transaction import ExportPlan, commit_export


class Exporter:
    OUTPUT_NAMES = (
            "intermediate/source_records.jsonl", "intermediate/generated_documents.jsonl",
            "intermediate/cleaned_field_pools.jsonl", "intermediate/task_views.jsonl",
            "intermediate/pipeline_traces.jsonl", "final/train_pairs.jsonl",
            "rejected/rejected_pairs.jsonl", "final/dataset_report.json",
        "intermediate/dataset_information.json", "final/all_candidate_pairs.jsonl",
    )

    def __init__(self, root, *, asset_root=None):
        self.root = Path(root)
        self.data_assets = DataAssetExporter(
            Path(asset_root) if asset_root is not None else self.root / "generated"
        )

    def preflight(self, *, overwrite=False):
        OutputOwnership(self.root, "export_manifest.json", self.OUTPUT_NAMES).preflight(overwrite=overwrite)
        DataAssetExporter(self.data_assets.root, overwrite=overwrite).preflight()

    def _jsonl(self, path, rows):
        self._contents[Path(path).relative_to(self.root).as_posix()] = serialize_jsonl(rows)

    def write(
        self,
        sources,
        documents,
        task_views,
        pairs,
        rejected,
        skeletons,
        alias_usage,
        pipeline_traces=None,
        dataset_information=None,
        *,
        overwrite=False,
        all_candidate_pairs=None,
    ):
        names = list(self.OUTPUT_NAMES[:-2])
        known = self.OUTPUT_NAMES
        if dataset_information is not None:
            names.append("intermediate/dataset_information.json")
        if all_candidate_pairs is not None:
            names.append("final/all_candidate_pairs.jsonl")
        ownership = OutputOwnership(self.root, "export_manifest.json", known)
        ownership.preflight(names, overwrite=overwrite)
        self._contents = {}
        self.data_assets = DataAssetExporter(self.data_assets.root, overwrite=overwrite)
        self.data_assets.preflight()
        final = self.root / "final"
        reject = self.root / "rejected"
        intermediate = self.root / "intermediate"
        source_rows = [asdict(source) for source in sources]
        document_rows = [asdict(document) for document in documents]
        pair_rows = [pair.to_dict() for pair in pairs]
        self._jsonl(intermediate / "source_records.jsonl", source_rows)
        self._jsonl(intermediate / "generated_documents.jsonl", document_rows)
        self._jsonl(
            intermediate / "cleaned_field_pools.jsonl",
            [
                {
                    "source_id": document.source_id,
                    "supported_facts": [asdict(fact) for fact in document.facts],
                    "field_bindings": [
                        asdict(binding) for binding in document.field_bindings
                    ],
                }
                for document in documents
            ],
        )
        self._jsonl(intermediate / "task_views.jsonl", task_views)
        self._jsonl(
            intermediate / "pipeline_traces.jsonl",
            [
                row.to_dict() if hasattr(row, "to_dict") else row
                for row in (pipeline_traces or [])
            ],
        )
        if dataset_information is not None:
            self._contents["intermediate/dataset_information.json"] = json.dumps(
                dataset_information, ensure_ascii=False, indent=2) + "\n"
        if all_candidate_pairs is not None:
            self._jsonl(final / "all_candidate_pairs.jsonl", all_candidate_pairs)
        self._jsonl(final / "train_pairs.jsonl", pair_rows)
        self._jsonl(reject / "rejected_pairs.jsonl", rejected)

        source_provenance = {
            source.source_id: source.provenance for source in sources
        }
        canonical = self.data_assets.plan(
            "base", pairs, source_provenance=source_provenance
        )
        per_text = Counter(pair.group_id for pair in pairs)
        binding_counts = Counter(
            binding.status
            for document in documents
            for binding in document.field_bindings
        )
        language_counts = Counter(
            (document.quality_audit.get("naturalness_judge") or {}).get(
                "status", "NOT_RUN"
            )
            for document in documents
        )
        consistency_counts = Counter()
        for document in documents:
            consistency_counts.update(
                (document.quality_audit.get("naturalness_judge") or {}).get("consistency_metrics", {})
            )
        document_ids = {document.source_id for document in documents}
        for row in rejected:
            if row.get("source_id") not in document_ids:
                consistency_counts.update(
                    ((row.get("quality_audit") or {}).get("naturalness_judge") or {}).get("consistency_metrics", {})
                )
        warning_counts = Counter(
            warning
            for document in documents
            for warning in (document.quality_audit.get("deterministic") or {}).get(
                "warnings", []
            )
        )

        table_values = []
        family_values = []
        split_values = []
        schema_values = []
        document_audit_rows = []
        for pair in pairs:
            provenance = source_provenance.get(pair.source_id, {})
            table_values.append(provenance.get("source_dataset") or pair.source_id)
            family_values.append(
                provenance.get("source_family")
                or provenance.get("source_dataset")
                or pair.source_id
            )
            split_values.append(provenance.get("split") or "UNSPECIFIED")
            if provenance.get("schema_fingerprint"):
                schema_values.append(provenance["schema_fingerprint"])
        for document in documents:
            provenance = source_provenance.get(document.source_id, {})
            document_audit_rows.append(
                {
                    "source_id": document.source_id,
                    "source_dataset": provenance.get("source_dataset"),
                    "split": provenance.get("split"),
                    "canonical_text": document.canonical_text,
                }
            )

        report = {
            "total_source_records": sum(len(source.records) for source in sources),
            "source_items": len(sources),
            "generated_texts": len(documents),
            "accepted_texts": len({pair.group_id for pair in pairs}),
            "rejected_texts": len({row.get("source_id") for row in rejected}),
            "final_task_pairs": len(pairs),
            "field_binding_status_distribution": dict(binding_counts),
            "naturalness_judge_status_distribution": dict(language_counts),
            **{key: consistency_counts[key] for key in (
                "judge_consistency_failures", "judge_consistency_retries",
                "judge_consistency_recovered", "judge_consistency_unresolved",
            )},
            "deterministic_text_warning_distribution": dict(warning_counts),
            "domain_distribution": dict(Counter(pair.domain for pair in pairs)),
            "task_count_distribution": dict(
                Counter(str(count) for count in per_text.values())
            ),
            "field_count_distribution": dict(
                Counter(str(len(pair.selected_canonical_fields)) for pair in pairs)
            ),
            "fixed_header_count": sum(
                pair.header_type == "fixed_header" for pair in pairs
            ),
            "open_header_count": sum(
                pair.header_type == "open_header" for pair in pairs
            ),
            "instruction_language_distribution": dict(
                Counter(pair.instruction_language for pair in pairs)
            ),
            "unique_instruction_skeletons": len(set(skeletons)),
            "unique_task_structure_fingerprints": len(
                {task_structure_fingerprint(pair) for pair in pairs}
            ),
            "field_alias_coverage": dict(alias_usage),
            "table_contribution": contribution_report(table_values),
            "source_family_contribution": contribution_report(family_values),
            "domain_contribution": contribution_report(pair.domain for pair in pairs),
            "split_distribution": dict(Counter(split_values)),
            "schema_fingerprint_distribution": dict(Counter(schema_values)),
            "unique_schema_fingerprints": len(set(schema_values)),
            "text_duplicate_statistics": duplicate_summary(document_audit_rows),
            "cross_split_duplicate_statistics": cross_split_duplicate_summary(
                document_audit_rows
            ),
            "duplicate_statistics": {
                "accepted_unique_task_view_ids": len(
                    {pair.task_view_id for pair in pairs}
                ),
                "accepted_unique_group_ids": len({pair.group_id for pair in pairs}),
            },
            "reject_reason_distribution": dict(
                Counter(
                    reason
                    for row in rejected
                    for reason in row.get("reject_reason", [])
                )
            ),
        }
        total = max(1, len(pairs))
        report["fixed_header_ratio"] = report["fixed_header_count"] / total
        report["open_header_ratio"] = report["open_header_count"] / total
        self._contents["final/dataset_report.json"] = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        legacy = ExportPlan(ownership, self._contents, {"files": names}, overwrite=overwrite)
        commit_export([canonical, legacy])
        return report
