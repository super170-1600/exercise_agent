from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from reverseie.augmentation.extreme.generator import ExtremeBranch, extreme_generation_contract
from reverseie.augmentation.extreme.models import ExtremeCandidate, ExtremeEvidence, ExtremeResult
from reverseie.augmentation.extreme.recipes import ExtremeRecipe, recipe_specs
from reverseie.core import FieldBinding, GeneratedDocument, SourceItem
from reverseie.data import load_configured_sources
from reverseie.generation import LLMClient
from reverseie.quality import NaturalnessJudge, TextValidator


GENERATION_SYSTEM = "Generate one grounded Extreme Difficulty information-extraction passage from structured source records. Preserve exact source values and record identities. Return only the requested JSON object."
INSTRUCTION_SYSTEM = "Write one open-schema information-extraction instruction. Describe the requested concepts semantically without copying canonical field names or answer values. Preserve the required output format. Return JSON only."
RECOVERABILITY_SYSTEM = "Judge whether a competent annotator can infer the requested target concepts from an open-schema instruction without seeing canonical field names. Return JSON only with status PASS or FAIL and a short reason."


class ExtremeBudgetedLLM:
    """Extreme-only aggregate call/token budget around the frozen provider."""
    def __init__(self, client: LLMClient, max_calls: int, max_total_tokens: int):
        self.client = client
        self.max_calls = max_calls
        self.max_total_tokens = max_total_tokens
        self.total_tokens = 0
        self._lock = threading.Lock()
        self.funnel = None

    @property
    def config(self):
        return self.client.config

    @property
    def calls(self):
        return self.client.calls

    def set_trace_context(self, *args, **kwargs):
        return self.client.set_trace_context(*args, **kwargs)

    def record_parser_error(self, *args, **kwargs):
        return self.client.record_parser_error(*args, **kwargs)

    def complete(self, system: str, user: str):
        with self._lock:
            audit_total = 0
            for path in Path(self.config["audit_dir"]).glob("call_*.json"):
                try:
                    audit_total += int(json.loads(path.read_text(encoding="utf-8")).get("total_tokens") or 0)
                except (OSError, ValueError):
                    continue
            self.total_tokens = max(self.total_tokens, audit_total)
            if self.calls >= self.max_calls:
                raise RuntimeError("EXTREME_PROVIDER_CALL_BUDGET_EXCEEDED")
            if self.total_tokens >= self.max_total_tokens:
                raise RuntimeError("EXTREME_TOKEN_BUDGET_EXCEEDED")
        completion = self.client.complete(system, user)
        with self._lock:
            self.total_tokens += int((completion.usage or {}).get("total_tokens") or 0)
            if self.funnel is not None:
                role = self.client._call_role(system, self.client.trace_context.get("stage"))
                from reverseie.generation import parse_usage
                self.funnel.add_usage(role, parse_usage(completion.usage))
        return completion


def stable_id(prefix: str, *parts: Any) -> str:
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return prefix + hashlib.sha256(raw.encode()).hexdigest()[:24]


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _public_sources(root: Path, limit: int) -> list[SourceItem]:
    pools: list[tuple[Path, list[SourceItem]]] = []
    for path in sorted((root / "configs/sources/public").glob("*.yaml")):
        lowered = path.name.lower()
        if any(token in lowered for token in ("odie", "test", "evaluation", "stage2", "ablation")):
            continue
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        rows = load_configured_sources(config, root)
        if not rows:
            continue
        pools.append((path, rows))
    selected: list[SourceItem] = []
    round_index = 0
    while len(selected) < limit:
        added = 0
        for path, rows in pools:
            start = round_index * 2
            if start >= len(rows):
                continue
            first = rows[start]
            records = list(first.records)
            if start + 1 < len(rows):
                records.extend(rows[start + 1].records)
            selected.append(SourceItem(first.source_id, first.domain, first.language, records[:2], {**first.provenance, "extreme_source_config": str(path)}))
            added += 1
            if len(selected) == limit:
                break
        if not added:
            break
        round_index += 1
    return selected


def _fields(source: SourceItem, recipe: ExtremeRecipe) -> list[str]:
    records = [{k: v for k, v in row.items() if not k.startswith("_") and v not in (None, "")} for row in source.records]
    if recipe == ExtremeRecipe.MULTI_RECORD_BINDING and len(records) >= 2:
        common = sorted(set(records[0]).intersection(records[1]))
        return common[:3]
    ranked = sorted(records[0], key=lambda field: (len(str(records[0][field])) > 80, field)) if records else []
    return ranked[:3]


def _records(source: SourceItem) -> list[dict[str, Any]]:
    output = []
    for index, record in enumerate(source.records):
        key = str(record.get("_record_key") or f"record_{index+1}")
        output.append({"_record_key": key, **{field: value for field, value in record.items() if not field.startswith("_")}})
    return output


def _sentence_location(text: str, evidence: str) -> tuple[int, int]:
    paragraphs = [part for part in re.split(r"\n\s*\n", text) if part.strip()]
    sentence_id = 0
    for paragraph_id, paragraph in enumerate(paragraphs):
        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", paragraph) if part.strip()]
        for sentence in sentences:
            sentence_id += 1
            if evidence in sentence:
                return sentence_id, paragraph_id
    return -1, -1


def _parse_json(content: str) -> dict[str, Any]:
    value = json.loads(content)
    if not isinstance(value, dict):
        raise ValueError("EXTREME_RESPONSE_NOT_OBJECT")
    return value


def _generation_payload(source: SourceItem, recipe: ExtremeRecipe, fields: list[str]) -> dict[str, Any]:
    return {
        "contract": extreme_generation_contract(recipe),
        "domain": source.domain,
        "language": source.language,
        "source_records": _records(source),
        "target_fields": fields,
        "rules": [
            "Copy every selected source value exactly into extreme_text.",
            "Every evidence string must be an exact contiguous quote from extreme_text.",
            "Do not invent facts, records, identities, dates, amounts, or measurements.",
            "For long distance, place target evidence in at least three genuinely separated sentences.",
            "For multi record, identify which record owns every repeated field value.",
            "Distractors must be explicitly preliminary/provisional and the final Gold must remain unambiguous.",
        ],
        "output_schema": {
            "extreme_text": "string",
            "evidence": [{"canonical_field": "string", "value": "exact source value", "evidence": "exact quote", "record_key": "string"}],
            "distractors": [{"value": "string", "semantic_related": "boolean", "answer_unambiguous": "boolean"}],
            "difficulty_factors": ["string"],
        },
    }


def _instruction(llm: LLMClient, source: SourceItem, fields: list[str], values: list[Any], open_schema: bool) -> str:
    llm.set_trace_context(None, source.source_id, "EXTREME_INSTRUCTION_CALL", ["EXTREME_INSTRUCTION"])
    payload = {
        "domain": source.domain, "target_fields": fields,
        "forbidden_exact_phrases": [field.replace("_", " ") for field in fields] if open_schema else [],
        "forbidden_answer_values": [str(value) for value in values],
        "open_schema": open_schema, "output_format": "JSON object",
        "required_output": {"instruction": "string"},
    }
    return str(_parse_json(llm.complete(INSTRUCTION_SYSTEM, json.dumps(payload, ensure_ascii=False)).content)["instruction"])


def _recoverability(llm: LLMClient, candidate: ExtremeCandidate) -> bool:
    llm.set_trace_context(None, candidate.source_id, "EXTREME_RECOVERABILITY_CALL", ["EXTREME_CAPABILITY"])
    payload = {"instruction": candidate.instruction, "target_concepts": candidate.canonical_fields, "required_output": {"status": "PASS | FAIL", "reason": "string"}}
    return _parse_json(llm.complete(RECOVERABILITY_SYSTEM, json.dumps(payload, ensure_ascii=False)).content).get("status") == "PASS"


def _training_pair(candidate: ExtremeCandidate, result: ExtremeResult) -> dict[str, Any]:
    lineage = [asdict(row) for row in candidate.evidence]
    headers = list(dict.fromkeys(candidate.canonical_fields))
    if candidate.recipe == ExtremeRecipe.MULTI_RECORD_BINDING.value:
        rows = []
        for record in candidate.source_records:
            rows.append([record.get("_record_key"), *[record.get(field) for field in headers]])
        gold = json.dumps({"columns": ["record_key", *headers], "rows": rows}, ensure_ascii=False)
        serializer = "columns_rows_json"
    else:
        values = [next((row.value for row in candidate.evidence if row.canonical_field == field), None) for field in headers]
        gold = json.dumps(dict(zip(headers, values)), ensure_ascii=False)
        serializer = "direct_json_object"
    return {
        "task_view_id": stable_id("extreme_tv_", candidate.sample_id, candidate.instruction),
        "group_id": stable_id("extreme_grp_", candidate.source_id),
        "source_id": candidate.source_id, "trace_id": stable_id("extreme_trace_", candidate.sample_id),
        "domain": candidate.domain, "language": "en", "instruction_language": "en",
        "canonical_text": candidate.extreme_text, "instruction": candidate.instruction,
        "gold_answer": gold, "gold_lineage": lineage,
        "selected_canonical_fields": headers, "surface_schema": {field: field for field in headers},
        "header_mode": "open", "header_type": "open_header", "serializer": serializer,
        "serializer_id": serializer, "output_format": serializer,
        "pair_gate_status": "ACCEPTED", "rejection_reason": [],
        "audit_metadata": {"extreme_v1": result.profile.to_dict(), "provider_provenance": candidate.provider_provenance, "base_text": candidate.base_text},
    }


def run(config_path: str | Path, *, enable: bool, source_limit: int | None = None, concurrency: int = 4) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[4]
    load_dotenv(root / ".env", override=False)
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if not enable:
        raise RuntimeError("EXTREME_EXPLICIT_ENABLE_REQUIRED")
    limit = min(int(source_limit or config["pilot"]["source_limit"]), 20)
    generation = yaml.safe_load((root / "configs/models/generation.all-domains-live.yaml").read_text(encoding="utf-8"))
    provider = dict(generation["provider"])
    output = root / config["output_root"]
    provider.update(
        audit_dir=str(output / "provider_calls"),
        max_calls=int(config["pilot"]["max_provider_calls"]),
        max_output_tokens=int(config["pilot"]["max_output_tokens"]),
        max_retry_output_tokens=int(config["pilot"]["max_output_tokens"]),
        truncation_retry_count=0,
    )
    llm = ExtremeBudgetedLLM(
        LLMClient(provider),
        int(config["pilot"]["max_provider_calls"]),
        int(config["pilot"]["max_total_tokens"]),
    )
    branch = ExtremeBranch.from_config(config)
    llm.funnel = branch.funnel
    specs = recipe_specs(config)
    source_rows = _public_sources(root, limit)
    recipes = list(ExtremeRecipe)

    def process(index_source: tuple[int, SourceItem]):
        index, source = index_source
        recipe = recipes[index % len(recipes)]
        fields = _fields(source, recipe)
        if len(fields) < specs[recipe].min_target_fields or not specs[recipe].eligible(_records(source), len(fields)):
            return {"source_id": source.source_id, "domain": source.domain, "recipe": recipe.value, "status": "REJECTED", "reasons": ["RECIPE_INELIGIBLE"]}
        llm.set_trace_context(None, source.source_id, "EXTREME_GENERATION_CALL", ["EXTREME_GENERATION"])
        try:
            generated = _parse_json(llm.complete(GENERATION_SYSTEM, json.dumps(_generation_payload(source, recipe, fields), ensure_ascii=False)).content)
            text = str(generated["extreme_text"])
            evidence = []
            source_records = _records(source)
            for row in generated.get("evidence") or []:
                sentence_id, paragraph_id = _sentence_location(text, str(row.get("evidence", "")))
                evidence.append(ExtremeEvidence(str(row["canonical_field"]), row["value"], str(row["evidence"]), str(row["record_key"]), sentence_id, paragraph_id, str(row["record_key"])))
            values = [row.value for row in evidence]
            factors = set(map(str, generated.get("difficulty_factors") or []))
            if specs[recipe].require_open_schema: factors.add("open_schema")
            if specs[recipe].require_retrieve: factors.add("retrieve")
            instruction = _instruction(llm, source, fields, values, specs[recipe].require_open_schema)
            candidate = ExtremeCandidate(stable_id("extreme_", source.source_id, recipe.value), source.source_id, source.domain, recipe.value, source_records, "", text, instruction, fields, values, evidence, factors, list(generated.get("distractors") or []), int(generated.get("valid_competitor_count") or 0), provider_provenance={"provider": llm.config["provider"], "model": llm.config["model"], "thinking": llm.config.get("thinking"), "reasoning_effort": llm.config.get("reasoning_effort")})
            document = GeneratedDocument(source.source_id, text, [], [FieldBinding(row.record_key, row.canonical_field, row.value, "SUPPORTED", row.evidence) for row in evidence])
            deterministic = TextValidator(yaml.safe_load((root / "configs/models/quality.yaml").read_text(encoding="utf-8"))).assess(document, source.language)
            natural = NaturalnessJudge(yaml.safe_load((root / "configs/models/quality.yaml").read_text(encoding="utf-8")).get("naturalness_judge", {}), llm)
            result, trace = branch.process(candidate, specs[recipe], semantic_judge=lambda row: _recoverability(llm, row), naturalness_judge=lambda _row: natural.evaluate(source, document, deterministic))
            if result.accepted:
                candidate.training_pair = _training_pair(candidate, result)
            return {"source_id": source.source_id, "domain": source.domain, "recipe": recipe.value, "status": result.profile.final_status, "candidate": candidate.to_dict(), "profile": result.profile.to_dict(), "trace": trace.to_dict(), "training_pair": candidate.training_pair, "reasons": result.rejection_reasons}
        except Exception as exc:
            return {"source_id": source.source_id, "domain": source.domain, "recipe": recipe.value, "status": "ERROR", "reasons": [f"{type(exc).__name__}:{exc}"]}

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        rows = list(executor.map(process, enumerate(source_rows)))
    accepted = [row for row in rows if row["status"] == "ACCEPTED"]
    rejected = [row for row in rows if row["status"] != "ACCEPTED"]
    _jsonl(output / "extreme_candidates.jsonl", rows)
    _jsonl(output / "extreme_accepted.jsonl", [row["training_pair"] for row in accepted])
    _jsonl(output / "extreme_rejected.jsonl", rejected)
    _jsonl(output / "extreme_profiles.jsonl", [row["profile"] for row in rows if row.get("profile")])
    report = {"source_candidates": len(source_rows), "generated": sum(row["status"] != "ERROR" for row in rows), "accepted": len(accepted), "rejected": len(rejected), "recipes": {recipe.value: sum(row["recipe"] == recipe.value for row in rows) for recipe in recipes}, "domain_distribution": dict(sorted(Counter(row["domain"] for row in rows).items())), "cost_funnel": branch.funnel.to_dict(), "provider_calls": llm.calls, "total_tokens": llm.total_tokens, "output_root": str(output)}
    (output / "extreme_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(prog="reverseie-extreme")
    parser.add_argument("--config", default="configs/augmentation/extreme_v1.yaml")
    parser.add_argument("--enable", action="store_true")
    parser.add_argument("--source-limit", type=int)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run(args.config, enable=args.enable, source_limit=args.source_limit, concurrency=args.concurrency), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
