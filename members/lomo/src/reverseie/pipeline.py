from __future__ import annotations

from reverseie.config.runs import record_configured_run, record_provider_identity

import logging
import os
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from reverseie.config import find_repository_root, load_config as load_pipeline_config
from reverseie.core import (
    ConfigurationError,
    GeneratedDocument,
    GenerationError,
    ProviderError,
    ProviderFatalError,
    SourceItem,
)
from reverseie.core.contracts import TaskPair
from reverseie.data import SourceDiversifier, load_configured_sources, load_sources
from reverseie.dataset.exporting import Exporter, write_jsonl
from reverseie.generation import LLMClient, TextGenerator, resolve_provider_config
from reverseie.pairing.tasks import AliasRegistry, GoldBuilder, LLMFirstInstructionGenerator, TaskGenerator
from reverseie.retrieval import ReferenceRetrievalError, ReferenceRetriever
from reverseie.quality import (
    Deduplicator,
    EvidenceChecker,
    NaturalnessJudge,
    PairValidator,
    QualityFilter,
    TextValidator,
)
from reverseie.trace import (
    DatasetInformationAggregator,
    StageTrace,
    TraceBuilder,
    TraceContext,
)

logger = logging.getLogger(__name__)


@dataclass
class PipelineComponents:
    llm: LLMClient
    generator: TextGenerator
    evidence: EvidenceChecker
    text_validator: TextValidator
    naturalness: NaturalnessJudge
    pair_validator: PairValidator
    quality: QualityFilter
    dedup: Deduplicator
    tasks: TaskGenerator
    reference: ReferenceRetriever | None = None
    blacklist: dict[str, dict[str, str]] = field(default_factory=dict)


@dataclass
class PipelineState:
    documents: list[GeneratedDocument] = field(default_factory=list)
    pairs: list[TaskPair] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)
    task_views: list[dict[str, Any]] = field(default_factory=list)
    all_candidate_pairs: list[dict[str, Any]] = field(default_factory=list)
    skeletons: list[str] = field(default_factory=list)
    alias_usage: Counter = field(default_factory=Counter)
    traces: list[StageTrace] = field(default_factory=list)
    sources: list[SourceItem] = field(default_factory=list)


def load_runtime_config(config_path: str | Path) -> tuple[Any, dict[str, Any], Path]:
    config = load_pipeline_config(config_path)
    repository_root = find_repository_root(config.path.parent)
    load_dotenv(repository_root / ".env", override=False)
    return config, config.values, repository_root


def preflight_provider_credentials(config: dict[str, Any]) -> None:
    generation = config["generation"]
    provider = resolve_provider_config(generation["provider"])
    if generation.get("mode", "mock") == "mock":
        return
    credential_name = provider.get("api_key_env")
    if not credential_name or not os.getenv(credential_name):
        raise ProviderError("PROVIDER_CREDENTIAL_NOT_LOADED")


def _parse_blacklist(entries: Any) -> dict[str, dict[str, str]]:
    """Map dataset(domain) -> field -> reason for enabled blacklist entries."""
    result: dict[str, dict[str, str]] = {}
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        if not entry.get("enabled", True):
            continue
        dataset = entry.get("dataset")
        field = entry.get("field")
        if not dataset or not field:
            continue
        result.setdefault(str(dataset), {})[str(field)] = str(entry.get("reason", ""))
    return result


def build_components(config: dict[str, Any]) -> PipelineComponents:
    seed = config["task"]["random_seed"]
    llm = LLMClient(config["generation"]["provider"])
    aliases = AliasRegistry(config["domains"]["aliases"], seed)
    tasks = TaskGenerator(
        config["task"], aliases, LLMFirstInstructionGenerator(llm, config["task"].get("instruction_generation", {})), GoldBuilder(), seed
    )
    generation = config["generation"]
    base_mode = generation.get("base_mode", "base")
    if base_mode not in {"base", "complex-direct", "complex-referenced"}:
        raise ConfigurationError(f"BASE_MODE_UNKNOWN:{base_mode}")
    reference_config: dict[str, Any] = {"enabled": False}
    if base_mode == "complex-referenced":
        reference_config = dict(generation.get("reference") or {})
        reference_config["enabled"] = True
        if not (reference_config.get("corpus_root") and reference_config.get("domain_map")):
            raise ConfigurationError("COMPLEX_REFERENCED_REQUIRES_REFERENCE_CONFIG")
    evidence_cfg = config["quality"].get("evidence", {}) or {}
    evidence = EvidenceChecker(
        date_config=evidence_cfg.get("date"),
        alias_config=evidence_cfg.get("field_aliases"),
    )
    return PipelineComponents(
        llm=llm,
        generator=TextGenerator(generation, llm),
        evidence=evidence,
        text_validator=TextValidator(config["quality"]),
        naturalness=NaturalnessJudge(
            config["quality"].get("naturalness_judge", {}), llm
        ),
        pair_validator=PairValidator(),
        quality=QualityFilter(),
        dedup=Deduplicator(config["quality"]["similarity_threshold"]),
        tasks=tasks,
        reference=ReferenceRetriever(reference_config),
        blacklist=_parse_blacklist(config["quality"].get("blacklist", [])),
    )


def load_pipeline_sources(
    config: dict[str, Any], repository_root: Path
) -> list[Any]:
    config_name = str(config.get("runtime_arguments", {}).get("config_path", "<unspecified>"))
    requested = config.get("source_path")
    file_sources = None
    # Explicit files are requirements, including in synthetic/mock configurations.
    if requested is not None:
        file_sources = load_sources(requested, config_name=config_name)
    if file_sources is not None:
        sources = file_sources
    elif "source" in config:
        sources = load_configured_sources(config["source"], repository_root)
    else:
        mode = config.get("source_mode")
        if mode not in {"synthetic", "demo", "mock"}:
            if mode is not None or config["generation"].get("mode") != "mock":
                raise ConfigurationError(f"SOURCE_REQUIRED: config={config_name}; declare source_mode=synthetic for demo inputs")
        seed = config["task"]["random_seed"]
        return SourceDiversifier(config["domains"], seed).generate(config["generation"]["source_count"])
    if not sources:
        raise ConfigurationError(f"SOURCE_EMPTY: requested={requested}; config={config_name}")
    return sources


def prepare_source_trace(source: Any) -> tuple[Any, TraceBuilder, dict[str, Any]]:
    context = TraceContext.from_source(source)
    traced_source = replace(source, trace_id=context.trace_id)
    trace = TraceBuilder(context)
    trace.source_and_normalization(traced_source)
    source_audit = {"source": asdict(traced_source), "trace_id": context.trace_id}
    return traced_source, trace, source_audit


def _reject_reference(
    source: Any,
    trace: TraceBuilder,
    source_audit: dict[str, Any],
    components: PipelineComponents,
    state: PipelineState,
    reason: str,
) -> None:
    state.rejected.append(
        components.quality.rejection(source.source_id, "reference", [reason], **source_audit)
    )
    trace.add("S6_BINDING", status="UNAVAILABLE", anomalies=[reason], metadata={"not_executed_due_to": reason})
    trace.add("S7_JUDGE", status="UNAVAILABLE", anomalies=[reason])
    trace.add("S8_TASK", status="UNAVAILABLE", anomalies=[reason])
    trace.add(
        "S9_PAIR",
        status="FAIL",
        outputs={"pair_gate_status": "REJECTED", "rejection_reason": [reason]},
        anomalies=[reason],
        recommended_repair_stage="S0_SOURCE",
    )


def _resolve_reference(
    source: Any,
    trace: TraceBuilder,
    source_audit: dict[str, Any],
    components: PipelineComponents,
    state: PipelineState,
) -> tuple[bool, str | None, dict[str, Any] | None]:
    """Resolve an optional reference text before generation.

    Returns ``(proceed, reference_text, reference_meta)``. When ``proceed`` is
    False the source was rejected (no generation). A dependency-level retrieval
    failure always rejects; a graceful ``NO_REFERENCE`` honours ``on_missing``
    (reject or fallback-to-direct with an explicit record).
    """
    if not components.reference or not components.reference.enabled:
        return True, None, None
    try:
        result = components.reference.retrieve(source)
    except ReferenceRetrievalError:
        _reject_reference(source, trace, source_audit, components, state, "REFERENCE_RETRIEVAL_FAILED")
        return False, None, None
    if result["status"] == "FOUND":
        ref = result["reference"]
        meta = {
            "status": "FOUND",
            "doc_id": ref.get("doc_id"),
            "score": ref.get("score"),
            "rank": ref.get("rank"),
            "title": ref.get("title", ""),
            "source": ref.get("source"),
        }
        source_audit["reference"] = meta
        return True, ref["text"], meta
    status = result["status"]
    if components.reference.on_missing == "reject":
        _reject_reference(source, trace, source_audit, components, state, status)
        return False, None, None
    meta = {"status": status, "reason": result.get("reason"), "fallback": "direct"}
    source_audit["reference"] = meta
    return True, None, meta


def generate_document(
    source: Any,
    trace: TraceBuilder,
    source_audit: dict[str, Any],
    components: PipelineComponents,
    state: PipelineState,
) -> Any | None:
    proceed, reference_text, reference_meta = _resolve_reference(
        source, trace, source_audit, components, state
    )
    if not proceed:
        return None
    try:
        document = components.generator.generate(
            source, trace.context,
            reference_text=reference_text, reference_meta=reference_meta,
        )
    except ProviderFatalError:
        raise
    except GenerationError as exc:
        error = str(exc)
        state.rejected.append(
            components.quality.rejection(
                source.source_id, "generation", [error], **source_audit
            )
        )
        trace.generation_failure(error)
        return None
    if reference_meta is not None:
        document = replace(
            document,
            generation_metadata={**document.generation_metadata, "reference": reference_meta},
        )
    trace.generation(source, document)
    return document


def validate_generated_text(
    source: Any,
    document: Any,
    trace: TraceBuilder,
    source_audit: dict[str, Any],
    components: PipelineComponents,
    state: PipelineState,
) -> dict[str, Any] | None:
    assessment = components.text_validator.assess(document, source.language)
    errors = list(assessment["hard_errors"])
    duplicate = components.dedup.check_text(document.canonical_text)
    if duplicate == "EXACT_DUPLICATE":
        errors.append(duplicate)
    elif duplicate:
        assessment["warnings"].append(duplicate)
    if not errors:
        return assessment

    trace.binding(document)
    trace.add(
        "S7_JUDGE",
        status="UNAVAILABLE",
        anomalies=errors,
        metadata={"not_executed_due_to": errors},
    )
    trace.add("S8_TASK", status="UNAVAILABLE", anomalies=errors)
    trace.add(
        "S9_PAIR",
        status="FAIL",
        outputs={"pair_gate_status": "REJECTED", "rejection_reason": errors},
        anomalies=errors,
        recommended_repair_stage="S5_SURFACE",
    )
    state.rejected.append(
        components.quality.rejection(
            source.source_id,
            "text_validation",
            errors,
            canonical_text=document.canonical_text,
            field_bindings=[asdict(item) for item in document.field_bindings],
            **source_audit,
        )
    )
    return None


def check_supported_facts(
    source: Any,
    document: Any,
    trace: TraceBuilder,
    source_audit: dict[str, Any],
    components: PipelineComponents,
    state: PipelineState,
) -> list[Any]:
    facts, fact_rejections = components.evidence.supported(document)
    excluded_fields = components.blacklist.get(source.domain, {})
    blacklist_excluded: list[dict[str, Any]] = []
    if excluded_fields:
        kept: list[Any] = []
        for fact in facts:
            if fact.canonical_field in excluded_fields:
                blacklist_excluded.append(
                    {"canonical_field": fact.canonical_field, "reason": excluded_fields[fact.canonical_field]}
                )
            else:
                kept.append(fact)
        facts = kept
    trace.binding(document, fact_rejections, blacklist_excluded=blacklist_excluded)
    if facts:
        return facts

    trace.add(
        "S7_JUDGE",
        status="UNAVAILABLE",
        anomalies=["NO_SAFE_FIELDS"],
        metadata={"not_executed_due_to": "NO_SAFE_FIELDS"},
    )
    trace.add("S8_TASK", status="UNAVAILABLE", anomalies=["NO_SAFE_FIELDS"])
    trace.add(
        "S9_PAIR",
        status="FAIL",
        outputs={
            "pair_gate_status": "REJECTED",
            "rejection_reason": ["NO_SAFE_FIELDS"],
        },
        anomalies=["NO_SAFE_FIELDS"],
        recommended_repair_stage="S6_BINDING",
    )
    state.rejected.append(
        components.quality.rejection(
            source.source_id,
            "evidence",
            ["NO_SAFE_FIELDS"],
            field_rejections=fact_rejections,
            field_bindings=[asdict(item) for item in document.field_bindings],
            **source_audit,
        )
    )
    return []


def evaluate_naturalness(
    source: Any,
    document: Any,
    assessment: dict[str, Any],
    trace: TraceBuilder,
    source_audit: dict[str, Any],
    components: PipelineComponents,
    state: PipelineState,
) -> tuple[Any, bool]:
    language_audit = components.naturalness.evaluate(
        source, document, assessment, trace.context
    )
    document = replace(
        document,
        quality_audit={
            "deterministic": assessment,
            "naturalness_judge": language_audit,
        },
    )
    judge_failed = language_audit["status"] == "FAIL"
    trace.judge(language_audit)
    if judge_failed:
        state.rejected.append(
            components.quality.rejection(
                source.source_id,
                "naturalness_judge",
                ["NATURALNESS_JUDGE_FAIL"],
                canonical_text=document.canonical_text,
                quality_audit=document.quality_audit,
                field_bindings=[asdict(item) for item in document.field_bindings],
                **source_audit,
            )
        )
    return document, judge_failed


def trace_naturalness_rejection(trace: TraceBuilder) -> None:
    reason = ["NATURALNESS_JUDGE_FAIL"]
    repair_stage = trace.rows[-1].recommended_repair_stage
    trace.add("S8_TASK", status="UNAVAILABLE", anomalies=reason)
    trace.add(
        "S9_PAIR",
        status="FAIL",
        outputs={"pair_gate_status": "REJECTED", "rejection_reason": reason},
        anomalies=reason,
        recommended_repair_stage=repair_stage,
    )


def build_pairs(
    source: Any,
    document: Any,
    facts: list[Any],
    judge_failed: bool,
    trace: TraceBuilder,
    source_audit: dict[str, Any],
    components: PipelineComponents,
    state: PipelineState,
) -> None:
    for pair in components.tasks.build(source, document, facts):
        pair.audit_metadata["text_quality"] = document.quality_audit
        errors = components.pair_validator.validate(pair)
        candidate_errors = (
            ["NATURALNESS_JUDGE_FAIL"] if judge_failed else []
        ) + errors
        pair.pair_gate_status = "REJECTED" if candidate_errors else "ACCEPTED"
        pair.rejection_reason = list(candidate_errors)
        candidate = {
            "pair": pair.to_dict(),
            "validation_errors": candidate_errors,
            "accepted": not candidate_errors,
        }
        state.task_views.append(candidate)
        state.all_candidate_pairs.append(candidate)
        trace.task_pair(pair, candidate_errors)
        if errors:
            state.rejected.append(
                components.quality.rejection(
                    source.source_id,
                    "pair_validation",
                    errors,
                    task_view_id=pair.task_view_id,
                    **source_audit,
                )
            )
            continue
        if judge_failed:
            continue
        state.pairs.append(pair)
        state.skeletons.append(
            components.dedup.instruction_skeleton(
                pair.instruction, list(pair.surface_schema)
            )
        )
        state.alias_usage.update(pair.surface_schema.keys())


def process_source(
    original_source: Any,
    components: PipelineComponents,
    state: PipelineState,
    collect_all_pairs: bool,
) -> None:
    source, trace, source_audit = prepare_source_trace(original_source)
    state.sources.append(source)
    try:
        document = generate_document(
            source, trace, source_audit, components, state
        )
        if document is None:
            return

        assessment = validate_generated_text(
            source, document, trace, source_audit, components, state
        )
        if assessment is None:
            return

        facts = check_supported_facts(
            source, document, trace, source_audit, components, state
        )
        if not facts:
            return

        document, judge_failed = evaluate_naturalness(
            source,
            document,
            assessment,
            trace,
            source_audit,
            components,
            state,
        )
        if judge_failed and not collect_all_pairs:
            trace_naturalness_rejection(trace)
            return

        state.documents.append(document)
        build_pairs(
            source,
            document,
            facts,
            judge_failed,
            trace,
            source_audit,
            components,
            state,
        )
    finally:
        state.traces.extend(trace.rows)


def finalize_pipeline(
    config: dict[str, Any],
    components: PipelineComponents,
    state: PipelineState,
    collect_all_pairs: bool,
    *, overwrite: bool = False,
) -> dict[str, Any]:
    dataset_information = DatasetInformationAggregator().aggregate(state.traces)
    asset_config = config.get("generated_data", {})
    if not isinstance(asset_config, dict):
        raise ConfigurationError("generated_data requires a mapping")
    exporter = Exporter(
        config["output_root"], asset_root=asset_config.get("root")
    )
    report = exporter.write(
        state.sources,
        state.documents,
        state.task_views,
        state.pairs,
        state.rejected,
        state.skeletons,
        state.alias_usage,
        state.traces,
        dataset_information,
        overwrite=overwrite,
        all_candidate_pairs=state.all_candidate_pairs if collect_all_pairs else None,
    )
    if collect_all_pairs:
        report["all_candidate_pairs"] = len(state.all_candidate_pairs)
    report["generated_data_assets"] = exporter.data_assets.manifest()
    report["provider_calls"] = components.llm.calls
    logger.info("Pipeline complete: %s", report)
    return report


def _preflight_export(config, arguments):
    asset_config = config.get("generated_data", {})
    if not isinstance(asset_config, dict):
        raise ConfigurationError("generated_data requires a mapping")
    Exporter(config["output_root"], asset_root=asset_config.get("root")).preflight(
        overwrite=arguments.get("overwrite", False))


@record_configured_run(preflight=_preflight_export)
def run(config_path: str | Path, *, overwrite: bool = False) -> dict[str, Any]:
    _, config, repository_root = load_runtime_config(config_path)
    preflight_provider_credentials(config)
    components = build_components(config)
    if config["generation"].get("mode") == "live":
        record_provider_identity(components.llm.config)
    sources = load_pipeline_sources(config, repository_root)
    state = PipelineState()
    collect_all_pairs = bool(config.get("collect_all_pairs", False))

    for source in sources:
        process_source(source, components, state, collect_all_pairs)

    return finalize_pipeline(config, components, state, collect_all_pairs, overwrite=overwrite)
