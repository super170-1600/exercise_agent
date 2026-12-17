from __future__ import annotations

import json
import random
from typing import Any

from reverseie.core import Fact, FieldBinding, GeneratedDocument, GenerationResult, SourceItem
from reverseie.core import GenerationError
from reverseie.quality import SourceFieldBinder
from reverseie.augmentation.fep import FEPSelector
from reverseie.quality.entropy import assess_document, load_bags, sample_rare


REWRITE_RULE = (
    "Rewrite the passage with different natural phrasings for field expressions; "
    "do not reuse the same wording as a previous attempt."
)

from .prompts import DEFAULT_RULES, DEFAULT_SYSTEM_PROMPT, DEFAULT_TASK


def _surface(value: Any, language: str) -> str:
    if isinstance(value, bool):
        return ("是" if value else "否") if language == "zh" else ("yes" if value else "no")
    return str(value)


class TextGenerator:
    """Generate text, then bind model-reported evidence back to source values.

    entropy_gate 配置(在 generation.*.yaml):
      enabled: true        # 生成后做词袋熵评估,不达标按 p_max 触发重抽
      bags: configs/bags/bag_store_expanded.json
      p_max: 0.30          # 表达概率超过该值视为模板化
      max_retry: 3         # 最多重抽轮数
      seed: 42
    """

    def __init__(self, config: dict[str, Any], llm):
        self.config, self.llm = config, llm
        self.binder = SourceFieldBinder()
        self.fep=FEPSelector(config.get("fep_path","data/generated/fep/fep_v3_domain_aware_high45.json"),config.get("fep_mode","off"))
        self.entropy_gate = config.get("entropy_gate", {})
        self._bags_cache = None

    def _load_bags(self):
        if self._bags_cache is None:
            self._bags_cache = load_bags(
                self.entropy_gate.get("bags", "configs/bags/bag_store.json")
            )
        return self._bags_cache

    def _fail(self, code: str, cause: Exception | None = None):
        if hasattr(self.llm, "record_parser_error"):
            self.llm.record_parser_error(code)
        if cause is None:
            raise GenerationError(code)
        raise GenerationError(code) from cause

    def _mock(self, source: SourceItem) -> GeneratedDocument:
        facts, sentences = [], []
        for record_index, record in enumerate(source.records, 1):
            pieces = []
            for field, value in record.items():
                if field.startswith("_"):
                    continue
                evidence = _surface(value, source.language)
                facts.append(Fact(f"f{record_index}_{len(facts)+1}", str(record["_record_key"]), field, value, evidence, type(value).__name__))
                pieces.append(f"{field}为{evidence}" if source.language == "zh" else f"the {field.replace('_', ' ')} was {evidence}")
            if source.language == "zh":
                sentences.append(("该记录显示" if record_index == 1 else "另一条记录显示") + "，".join(pieces) + "。")
            else:
                sentences.append(("The record noted that " if record_index == 1 else "A second record noted that ") + ", while ".join(pieces) + ".")
        bindings = [FieldBinding(fact.record_key, fact.canonical_field, fact.value, "SUPPORTED", fact.evidence, fact_id=fact.fact_id) for fact in facts]
        return GeneratedDocument(source.source_id, " ".join(sentences), facts, bindings)

    @staticmethod
    def _validate_shape(data: Any) -> None:
        if not isinstance(data, dict) or set(data) != {"canonical_text", "facts"}:
            raise GenerationError("GENERATION_SCHEMA_MISMATCH")
        if not isinstance(data["canonical_text"], str) or not data["canonical_text"].strip():
            raise GenerationError("GENERATION_SCHEMA_MISMATCH")
        if not isinstance(data["facts"], list):
            raise GenerationError("GENERATION_SCHEMA_MISMATCH")
        fact_schema = Fact.json_schema()
        required = set(fact_schema["required"])
        allowed = set(fact_schema["properties"])
        for row in data["facts"]:
            if not isinstance(row, dict) or not required <= set(row) <= allowed:
                raise GenerationError("GENERATION_SCHEMA_MISMATCH")
            for key in ("fact_id", "record_key", "canonical_field", "evidence"):
                if not isinstance(row[key], str):
                    raise GenerationError("GENERATION_SCHEMA_MISMATCH")
            if "semantic_type" in row and not isinstance(row["semantic_type"], str):
                raise GenerationError("GENERATION_SCHEMA_MISMATCH")

    def generate(self, source: SourceItem, trace_context=None, extra_rules: list[str] | None = None,
                 reference_text: str | None = None, reference_meta: dict[str, Any] | None = None) -> GeneratedDocument:
        if self.config.get("single_record", False) and len(source.records) != 1:
            raise GenerationError("BASE_REQUIRES_SINGLE_RECORD")
        fep_guidance=self.fep.select(source)
        if self.config.get("mode", "mock") == "mock":
            document=self._mock(source)
            return GeneratedDocument(document.source_id,document.canonical_text,document.facts,document.field_bindings,document.quality_audit,getattr(trace_context,"trace_id",source.trace_id),{"fep_mode":self.fep.mode,"fep_guidance":fep_guidance})
        if self.entropy_gate.get("enabled", False):
            return self._generate_with_gate(source, trace_context, fep_guidance, extra_rules, reference_text, reference_meta)
        return self._generate_once(source, trace_context, fep_guidance, extra_rules, reference_text, reference_meta)

    def _generate_with_gate(self, source, trace_context, fep_guidance, extra_rules,
                            reference_text=None, reference_meta=None):
        gate = self.entropy_gate
        p_max = float(gate.get("p_max", 0.30))
        max_retry = int(gate.get("max_retry", 3))
        rng = random.Random(gate.get("seed", 42))
        bags = self._load_bags()
        used: set[str] = set()
        guidance = list(fep_guidance or [])
        gate_meta = {"rounds": 0, "fields": {}}
        final_low = []
        for attempt in range(max_retry + 1):
            injected = {
                item["field_name"]: item["sampled_expression"]
                for item in guidance
                if item.get("field_name") and item.get("sampled_expression")
            } if attempt else {}
            rules = list(extra_rules or [])
            if attempt:
                rules.append(REWRITE_RULE)
            document = self._generate_once(source, trace_context, guidance, rules or None, reference_text, reference_meta)
            low, details = assess_document(document, source, bags, p_max, injected=injected)
            gate_meta["rounds"] = attempt + 1
            gate_meta["fields"] = {item["field"]: item for item in details}
            final_low = low
            if not low:
                break
            guidance = []
            for entry in low:
                bag = bags.get(entry["field"])
                if not bag:
                    continue
                rare = sample_rare(bag, rng, used | {entry["expression"]})
                if rare:
                    used.add(rare)
                    guidance.append({
                        "field_id": f"{source.domain}.{entry['field']}",
                        "field_name": entry["field"],
                        "field_concept": entry["field"].replace("_", " "),
                        "pool_version": "bag_entropy",
                        "selector": "RARE_WEIGHTED_SAMPLE",
                        "selected_mode": "bag_entropy",
                        "candidate_count": len(bag["expressions"]),
                        "sampled_expression": rare,
                        "sampled_description": None,
                    })
        gate_meta["triggered"] = bool(final_low)
        gate_meta["p_max"] = p_max
        metadata = dict(document.generation_metadata or {})
        metadata["entropy_gate"] = gate_meta
        return GeneratedDocument(document.source_id, document.canonical_text, document.facts,
                                 document.field_bindings, document.quality_audit,
                                 document.trace_id, metadata)

    def _generate_once(self, source: SourceItem, trace_context=None,
                       fep_guidance: list[dict] | None = None,
                       extra_rules: list[str] | None = None,
                       reference_text: str | None = None,
                       reference_meta: dict[str, Any] | None = None) -> GeneratedDocument:
        records = [
            {"record_key": f"record_{index}", "fields": {key: value for key, value in record.items() if not key.startswith("_")}}
            for index, record in enumerate(source.records, 1)
        ]
        schema = GenerationResult.json_schema()
        prompt = {
            "task": self.config.get("task", DEFAULT_TASK),
            "domain": source.domain,
            "language": source.language,
            "source_records": records,
            "rules": list(self.config.get("rules", DEFAULT_RULES)),
            "output_schema": schema,
        }
        if extra_rules:
            prompt["rules"].extend(extra_rules)
        if reference_text is not None:
            prompt["reference_text"] = reference_text
            if reference_meta:
                prompt["reference_meta"] = reference_meta
        if fep_guidance:
            prompt["field_expression_guidance"]=[{"field_concept":x["field_concept"],"preferred_lexical_cue":x["sampled_expression"],**({"semantic_description_cue":x["sampled_description"]} if x["sampled_description"] else {})} for x in fep_guidance]
            prompt["field_expression_guidance_rules"]=["Use the selected lexical expression naturally when appropriate.","Preserve the original field semantics and value.","Do not mechanically copy the phrase if it makes the passage unnatural.","Do not introduce a narrower or broader field meaning.","A semantic description cue is semantic guidance, not a phrase that must be copied verbatim."]
        if hasattr(self.llm,"set_trace_context"):
            self.llm.set_trace_context(getattr(trace_context,"trace_id",source.trace_id),source.source_id,"GENERATION_CALL",["S2_FIELD_SELECTION","S3_LEXICALIZATION","S4_DISCOURSE","S5_SURFACE"])
        completion = self.llm.complete(self.config.get("system_prompt", DEFAULT_SYSTEM_PROMPT), json.dumps(prompt, ensure_ascii=False))
        try:
            data = json.loads(completion.content)
        except json.JSONDecodeError as exc:
            self._fail("GENERATION_INVALID_JSON", exc)
        try:
            self._validate_shape(data)
            if len({row["fact_id"] for row in data["facts"]}) != len(data["facts"]):
                raise GenerationError("GENERATION_SCHEMA_MISMATCH")
            facts, bindings = self.binder.bind(source, data["canonical_text"], data["facts"])
        except (GenerationError, RuntimeError) as exc:
            self._fail("GENERATION_SCHEMA_MISMATCH", exc)
        if self.config.get("require_full_coverage", False):
            missing = [b for b in bindings if b.status != "SUPPORTED"]
            if missing:
                detail = ";".join(f"{b.canonical_field}:{b.status}" for b in missing)
                raise GenerationError(f"GENERATION_INCOMPLETE_COVERAGE:{detail}")
        result = GenerationResult(data["canonical_text"], facts)
        return GeneratedDocument(source.source_id,result.canonical_text,result.facts,bindings,trace_id=getattr(trace_context,"trace_id",source.trace_id),generation_metadata={"fep_mode":self.fep.mode,"fep_guidance":fep_guidance})
