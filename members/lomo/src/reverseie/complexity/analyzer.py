"""Single independent entry point; never changes generation or training objects."""
from copy import deepcopy
from dataclasses import asdict
from typing import Any, Mapping

from reverseie.core import SourceItem, TaskPair
from reverseie.core.contracts import FusionSample, SelectionSpec
from reverseie.dataset.exporting.reading import positive_task_pair as as_pair
from reverseie.task import TaskSpecification

from .contracts import ComplexityResult, ComplexityVector, VERSION, unavailable
from .schema_stats import SchemaStatistics
from . import measurement_metrics as metrics
from .provenance import atomic_evidence, gold_evidence, text_digest


class IEComplexityAnalyzer:
    def __init__(self, *, schema_stats: SchemaStatistics | None = None, schema_mapper=None, schema_registry=None):
        if schema_stats is not None and not isinstance(schema_stats, SchemaStatistics):
            raise ValueError("INVALID_SCHEMA_REFERENCE_TYPE")
        self.schema_stats = schema_stats
        from reverseie.augmentation.expression_pool.schema_mapper import SchemaMapper
        if schema_mapper is not None and not isinstance(schema_mapper, SchemaMapper):
            raise ValueError("INVALID_SCHEMA_MAPPER")
        self.schema_mapper = schema_mapper
        from reverseie.augmentation.expression_pool.registry import SchemaExpressionRegistry
        if schema_registry is not None and not isinstance(schema_registry, SchemaExpressionRegistry):
            raise ValueError("INVALID_SCHEMA_REGISTRY")
        self.schema_registry = schema_registry

    def analyze_primary_schema(self, sample: Any, *, expression_provenance=None,
                               mode: str = "provenance") -> dict:
        """Score a final visible task plus explicitly supplied Registry evidence.

        Observable mode never reads supplied hidden evidence. This standalone API
        also accepts normalized Registry outputs without inventing TaskPair lineage.
        """
        if mode not in {"provenance", "observable"}:
            raise ValueError("INVALID_COMPLEXITY_MODE")
        from .primary import primary_schema_audit
        return primary_schema_audit(sample, self.schema_mapper, registry=self.schema_registry,
            expression_provenance=expression_provenance if mode == "provenance" else None)

    def analyze(self, sample: Any, provenance: Mapping[str, Any] | None = None,
                *, mode: str = "provenance") -> ComplexityResult:
        if mode == "observable":
            from .observable import analyze_observable
            from .primary import attach_primary
            return attach_primary(analyze_observable(sample, self.schema_stats), sample, self.schema_mapper,
                                  registry=self.schema_registry)
        if mode != "provenance":
            raise ValueError("INVALID_COMPLEXITY_MODE")
        result = self._analyze_provenance(sample, provenance)
        from .primary import attach_primary
        visible = sample
        if isinstance(sample, FusionSample):
            visible = as_pair(provenance["base_pair"])
            visible.canonical_text = sample.input_text
        return attach_primary(result, visible, self.schema_mapper, registry=self.schema_registry,
                              expression_provenance=(provenance or {}).get("schema_expressions"))

    def _analyze_provenance(self, sample: Any, provenance: Mapping[str, Any] | None) -> ComplexityResult:
        provenance = dict(provenance or {})
        if isinstance(sample, FusionSample):
            if "base_pair" not in provenance:
                raise ValueError("FUSION_BASE_PAIR_REQUIRED")
            pair = as_pair(provenance["base_pair"])
            if pair.task_view_id != sample.base_task_view_id:
                raise ValueError("FUSION_BASE_PAIR_MISMATCH")
            pair.canonical_text = sample.input_text
            pair.audit_metadata["fusion"] = {
                **deepcopy(sample.metadata), **sample.context().to_dict(),
                "fusion_id": sample.fusion_id, "selected_fields": list(sample.selected_fields),
            }
        else:
            pair = as_pair(sample)
        try:
            spec = TaskSpecification.from_pair(pair)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"COMPLEXITY_INVALID_TASK_CONTRACT:{exc}") from exc
        fusion = pair.audit_metadata.get("fusion")
        if fusion is not None and not isinstance(fusion, dict):
            raise ValueError("COMPLEXITY_INVALID_FUSION_METADATA")
        record_error = None
        records = targets = None
        distractors = []
        selected = list(spec.target_fields)
        source_label = None
        try:
            if fusion is not None:
                targets = deepcopy(fusion["target_records"])
                distractors = deepcopy(fusion["context_records"])
                selected = list(fusion["selected_fields"])
                if not isinstance(targets, dict) or not isinstance(distractors, (list, tuple)):
                    raise ValueError("invalid_record_metadata")
                for name, actual in (("target_count", len(targets)), ("distractor_count", len(distractors))):
                    if name in fusion and (type(fusion[name]) is not int or fusion[name] != actual):
                        raise ValueError("inconsistent_record_counts")
                records = dict(targets)
                for i, row in enumerate(distractors):
                    key = row.get("_record_key", f"context:{i}")
                    if key in records:
                        raise ValueError("duplicate_candidate_record_identity")
                    records[key] = row
                source_label = "audit_metadata.fusion.target_records/context_records"
            elif "source" in provenance:
                source = provenance["source"]
                source = asdict(source) if isinstance(source, SourceItem) else source
                if source["source_id"] != pair.source_id:
                    raise ValueError("source_identity_mismatch")
                rows = source["records"]
                records = {r["_record_key"]: r for r in rows}
                if len(records) != len(rows):
                    raise ValueError("duplicate_candidate_record_identity")
                targets = {key: records[key] for key in spec.target_records}
                distractors = [r for key, r in records.items() if key not in targets]
                selected = list(provenance.get("selected_fields", spec.target_fields))
                source_label = "provenance.source.records"
            if records is not None:
                if (not records or set(targets) != set(spec.target_records)
                        or any(not isinstance(key, str) or not key or not isinstance(r, dict)
                               for key, r in records.items())):
                    raise ValueError("invalid_record_metadata")
                spec.validate_pair(pair, targets)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            record_error = str(exc) or "invalid_record_metadata"
            records = targets = None
        selectors = spec.target_selectors or (
            {spec.target_records[0]: spec.target_selector} if spec.task_type == "single_target" else {})
        selector_error = None
        if "selection_spec" in pair.audit_metadata:
            try:
                selection = pair.audit_metadata["selection_spec"]
                if not isinstance(selection, SelectionSpec):
                    selection = SelectionSpec.from_dict(selection)
                selectors = ({s.record_key: {c.field: c.value for c in s.constraints}
                              for s in selection.target_selectors} if selection.target_selectors else
                             {spec.target_records[0]: {c.field: c.value for c in selection.constraints}}
                             if spec.task_type == "single_target" and not selection.all_records else {})
                full_selectors = spec.target_selectors or (
                    {spec.target_records[0]: spec.target_selector} if spec.task_type == "single_target" else {})
                if any(key not in full_selectors or any(
                        field not in full_selectors[key] or full_selectors[key][field] != value
                        for field, value in clause.items()) for key, clause in selectors.items()):
                    raise ValueError("selection_identity_conflict")
                if selection.all_records and spec.extraction_scope != "all_records":
                    raise ValueError("selection_scope_conflict")
            except (TypeError, ValueError, KeyError) as exc:
                selector_error = str(exc)
        results = {}
        results["C_A"] = (unavailable("invalid_target_selector", detail=selector_error) if selector_error else
                          unavailable("missing_target_selector") if not selectors or any(not s for s in selectors.values()) else
                          metrics.candidate_ambiguity(targets, distractors, selectors) if targets is not None else
                          unavailable("invalid_record_metadata" if record_error else "missing_record_provenance",
                                      detail=record_error))
        results["C_Q"] = (metrics.target_selection(len(records), len(spec.target_records)) if records is not None
                          else unavailable("invalid_record_metadata" if record_error else "missing_record_provenance",
                                           detail=record_error))
        results["C_O"] = metrics.output_cardinality(pair.gold_lineage)
        if results["C_O"].value is not None:
            gold_fields = {key: set() for key in spec.target_records}
            for fact in pair.gold_lineage:
                gold_fields[fact["record_key"]].add(fact["canonical_field"])
            if (any(fields != set(spec.target_fields) for fields in gold_fields.values())
                    or any(pair.surface_schema.get(f.get("surface_field")) != f["canonical_field"]
                           for f in pair.gold_lineage)):
                results["C_O"] = unavailable("invalid_gold_lineage_coverage")
        results["C_S"] = metrics.schema_uncertainty(pair.header_type, pair.domain, spec.target_fields, self.schema_stats)
        raw_atomic = provenance.get("atomic_evidence", (fusion or {}).get("atomic_evidence", {}))
        facts, fact_error = atomic_evidence(pair.canonical_text, raw_atomic, records, selected)
        evidence = gold_evidence(pair, facts, explicit_error=fact_error if raw_atomic else None)
        results["C_E"] = metrics.evidence_dispersion(evidence["groups"], evidence["count"])
        results["C_D"] = metrics.evidence_distance(evidence["spans"], len(pair.canonical_text))
        if evidence.get("reason"):
            for code in ("C_E", "C_D"):
                if results[code].value is None:
                    results[code] = unavailable(evidence["reason"])
        results["C_M"] = (metrics.record_mixing([f["record_key"] for f in facts],
                                               [(f["start"], f["end"]) for f in facts], len(pair.canonical_text))
                          if facts is not None else unavailable(fact_error or "missing_record_provenance"))
        if results["C_O"].value is None:
            for code in ("C_E", "C_D"):
                results[code] = unavailable(results["C_O"].audit["reason"])
            if pair.header_type == "open_header":
                results["C_S"] = unavailable(results["C_O"].audit["reason"])
        audit = {code: {"status": "available" if result.value is not None else "unavailable", **result.audit}
                 for code, result in results.items()}
        audit["input"] = {"task_view_id": pair.task_view_id, "fusion_id": (fusion or {}).get("fusion_id"),
                          "source_id": pair.source_id, "text_sha256": text_digest(pair.canonical_text),
                          "record_source": source_label, "record_error": record_error,
                          "evidence_source": evidence.get("source"), "group_source": evidence.get("group_source"),
                          "schema_field_namespace": "canonical"}
        return ComplexityResult(VERSION, ComplexityVector(*(results[c].value for c in
                                ("C_E", "C_D", "C_A", "C_M", "C_Q", "C_O", "C_S"))), audit)
