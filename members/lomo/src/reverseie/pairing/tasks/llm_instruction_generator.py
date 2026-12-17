from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import asdict, dataclass, replace
from typing import Any

from reverseie.core.contracts.selection import SelectionSpec, full_selection

from .diverse_instruction_generator import InstructionGenerator as TemplateInstructionGenerator


GENERATOR_VERSION = "instruction_v1"
STYLES = ("direct", "conversational", "goal_oriented", "semantic", "concise", "formal")
SEMANTIC_TERMS = {
    "issue_date": ("issue date", "issued", "issuance"),
    "application_date": ("application date", "applied", "application"),
    "total_fee": ("total fee", "fee", "amount charged"),
    "owner_name": ("owner name", "owner"),
    "business_name": ("business name", "business"),
    "hospital_name": ("hospital name", "hospital", "treated"),
    "diagnosis": ("diagnosis", "clinical issue", "condition"),
    "treatment": ("treatment", "treated", "care provided"),
}
KNOWN_FIELDS = {phrase: field for field, phrases in SEMANTIC_TERMS.items() for phrase in (field.replace("_", " "), *phrases)}
UNDEFINED_POLICY_PATTERNS = (
    re.compile(r"\b(?:if|when)\b.{0,40}\b(?:missing|absent|unavailable|unknown)\b", re.I),
    re.compile(r"\b(?:use|return|fill(?:\s+in)?)\s+(?:an?\s+)?(?:empty\s+string|null|none|n/?a|default)\b", re.I),
    re.compile(r"\b(?:infer|guess|estimate|deduce)\b.*\b(?:uncertain|missing|absent|unknown)\b", re.I),
    re.compile(r"\b(?:sort|order)\s+(?:the\s+)?(?:result|results|rows|records)\s+by\b", re.I),
    re.compile(r"\b(?:aggregate|average|sum|count|group)\s+(?:the\s+)?(?:result|results|rows|records|values)\b", re.I),
    re.compile(r"(?:缺失|缺少|不存在|不确定).{0,16}(?:空字符串|null|N/A|默认|推断|猜测|估计)", re.I),
    re.compile(r"(?:按|依照).{0,12}(?:排序|排列)"),
    re.compile(r"(?:聚合|汇总|求和|平均|分组).{0,12}(?:结果|记录|数值|字段)"),
)


@dataclass(frozen=True)
class InstructionContract:
    task_type: str
    requested_fields: tuple[str, ...]
    field_aliases: dict[str, str]
    header_mode: str
    serializer: str
    language: str
    domain: str
    all_records: bool = False
    task_spec: dict | None = None
    selection_spec: SelectionSpec | None = None


@dataclass(frozen=True)
class InstructionResult:
    instruction: str
    source: str
    attempts: int
    fallback_used: bool
    style: str
    validation_status: str
    validation_errors: tuple[str, ...]
    generator_version: str = GENERATOR_VERSION


class InstructionValidator:
    def validate(self, instruction: str, contract: InstructionContract, *, gold_values: tuple[Any, ...] = ()) -> list[str]:
        text = instruction.strip(); folded = text.casefold(); errors=[]
        if not text: return ["INSTRUCTION_EMPTY"]
        if not 12 <= len(text) <= 600: errors.append("INSTRUCTION_LENGTH_INVALID")
        if contract.language == "zh" and not re.search(r"[\u3400-\u9fff]", text): errors.append("INSTRUCTION_LANGUAGE_MISMATCH")
        if contract.language == "en" and re.search(r"[\u3400-\u9fff]", text): errors.append("INSTRUCTION_LANGUAGE_MISMATCH")
        if contract.selection_spec:
            permitted_pairs = {c.field: c.value for c in contract.selection_spec.constraints}
            for match in re.finditer(r'\b([A-Za-z_]\w*)\s*=\s*("[^"\n]*"|\S+)', text):
                field, literal = match.groups()
                try:
                    value = json.loads(literal.rstrip(";."))
                except ValueError:
                    value = literal.rstrip(";.")
                if field not in permitted_pairs or value != permitted_pairs[field]:
                    errors.append("INSTRUCTION_SELECTION_CONFLICT")
        permitted = [c.value for c in contract.selection_spec.constraints] if contract.selection_spec else []
        for value in gold_values:
            if value in permitted:
                continue
            raw=str(value).strip().casefold(); forms={raw,raw.replace(",","")}
            try:
                number=float(re.sub(r"[^\d.+-]","",raw));forms.update({str(number),f"{number:.2f}",f"${number:.2f}"})
            except ValueError: pass
            if raw and any(len(form)>=2 and form in folded for form in forms): errors.append("INSTRUCTION_GOLD_VALUE_LEAKAGE");break
        required={"direct_json_object":("json",),"columns_rows_json":("json","columns","rows"),"markdown_table":("markdown","table")}[contract.serializer]
        if not all(term in folded for term in required): errors.append("INSTRUCTION_SERIALIZER_MISSING")
        conflicts={"direct_json_object":("markdown table","columns and rows"),"columns_rows_json":("markdown table",),"markdown_table":("json","columns and rows")}[contract.serializer]
        if any(term in folded for term in conflicts): errors.append("INSTRUCTION_SERIALIZER_CONFLICT")
        if contract.header_mode != "open_header":
            for field in contract.requested_fields:
                terms={field.casefold(),field.replace("_"," ").casefold(),contract.field_aliases.get(field,field).casefold(),*SEMANTIC_TERMS.get(field,())}
                if not any(term and term in folded for term in terms): errors.append(f"INSTRUCTION_FIELD_MISSING:{field}")
        if any(pattern.search(text) for pattern in UNDEFINED_POLICY_PATTERNS):
            errors.append("INSTRUCTION_UNDEFINED_POLICY")
        allowed=set(contract.requested_fields)
        if contract.selection_spec:
            allowed.update(c.field for c in contract.selection_spec.constraints)
        for phrase,field in KNOWN_FIELDS.items():
            if phrase in folded and field not in allowed: errors.append(f"INSTRUCTION_EXTRA_FIELD:{field}")
        return sorted(set(errors))


class LLMFirstInstructionGenerator:
    def __init__(self, llm: Any, config: dict[str, Any] | None = None, template: TemplateInstructionGenerator | None = None):
        self.llm=llm;self.config=config or {};self.template=template or TemplateInstructionGenerator();self.validator=InstructionValidator();self.cache={};self._locks_guard=threading.Lock();self._key_locks={}

    def _key_lock(self, key: str) -> threading.Lock:
        with self._locks_guard:
            return self._key_locks.setdefault(key, threading.Lock())

    def variant_count(self, header_type: str, language: str) -> int: return max(len(STYLES),self.template.variant_count(header_type,language))

    def _fallback(self, contract, intent, variant):
        aliases=[contract.field_aliases[field] for field in contract.requested_fields]
        return self.template.render(contract.header_mode,aliases,contract.language,contract.serializer,intent,contract.all_records,variant)

    def _generate(self, contract: InstructionContract, *, gold_values: tuple[Any,...], intent: str, variant_index: int) -> InstructionResult:
        style=STYLES[variant_index%len(STYLES)];fallback=self._fallback(contract,intent,variant_index)
        if self.config.get("mode","template")!="llm_first" or self.llm is None or contract.header_mode=="open_header":
            return InstructionResult(fallback,"template_fallback",0,True,style,"FALLBACK_SAFE_MODE",())
        key=hashlib.sha256(json.dumps({"contract":asdict(contract),"gold_values":gold_values,"style":style,"variant":variant_index,"version":GENERATOR_VERSION},ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        with self._key_lock(key):
            if key in self.cache:return self.cache[key]
            system="Write one natural information-extraction instruction from a frozen task contract. The framework decides WHAT; you decide only HOW to say it. Never add or remove fields, change the output format, or invent answer values. Return JSON with instruction and style."
            feedback=[];attempts=int(self.config.get("max_retries",1))+1
            for attempt in range(1,attempts+1):
                payload={"contract":{k: v for k, v in asdict(contract).items() if k != "task_spec"},"style":style,"style_guidance":"Vary sentence structure naturally; do not copy stock wording. Express only the supplied selection constraints; never invent additional identifying conditions.","validator_feedback":feedback}
                if contract.selection_spec is not None:
                    payload["contract"]["selection_spec"] = contract.selection_spec.to_dict()
                completion=self.llm.complete(system,json.dumps(payload,ensure_ascii=False,sort_keys=True))
                try:
                    parsed=json.loads(completion.content);instruction=str(parsed.get("instruction") or "").strip();reported_style=str(parsed.get("style") or style)
                except (json.JSONDecodeError,AttributeError):instruction="";reported_style=style
                feedback=self.validator.validate(instruction,contract,gold_values=gold_values)
                if not feedback:
                    result=InstructionResult(instruction,"llm",attempt,False,reported_style,"PASS",());self.cache[key]=result;return result
            result=InstructionResult(fallback,"template_fallback",attempts,True,style,"FALLBACK_AFTER_VALIDATION",tuple(feedback));self.cache[key]=result;return result

    def generate(self, contract, *, gold_values, intent, variant_index):
        selection = contract.selection_spec
        if selection is None and contract.task_spec:
            from reverseie.task import TaskSpecification
            selection = full_selection(TaskSpecification(**contract.task_spec))
        contract = replace(contract, task_spec=None, selection_spec=selection)
        if selection is not None and selection.target_selectors:
            from reverseie.task import scope_instruction
            text = scope_instruction(self._fallback(contract, intent, variant_index), selection, contract.language)
            return InstructionResult(text, "template_fallback", 0, True,
                                     STYLES[variant_index % len(STYLES)], "FALLBACK_SAFE_MODE", ())
        result = self._generate(contract, gold_values=gold_values, intent=intent, variant_index=variant_index)
        if selection is not None:
            from reverseie.task import scope_instruction, InstructionValidator as ScopeValidator
            text = scope_instruction(result.instruction, selection, contract.language)
            if selection.constraints and ScopeValidator().validate(text, selection):
                text = scope_instruction(self._fallback(contract,intent,variant_index),selection,contract.language)
                result = replace(result, source="template_fallback",fallback_used=True,
                                 validation_status="FALLBACK_AFTER_VALIDATION",
                                 validation_errors=("TASK_SCOPE_CONFLICT",))
            return replace(result,instruction=text)
        return result
