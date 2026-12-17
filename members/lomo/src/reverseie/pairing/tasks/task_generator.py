from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict

from reverseie.core import TaskPair
from reverseie.pairing.selectors import SelectorPolicy
from .llm_instruction_generator import InstructionContract
from reverseie.task import create_spec, scope_instruction, InstructionValidator


def _weighted(rng, mapping):
    values=list(mapping); return rng.choices(values,weights=[mapping[x] for x in values],k=1)[0]


def _stable_id(prefix, *parts):
    payload=json.dumps(parts,ensure_ascii=False,sort_keys=True,separators=(",",":"))
    return prefix+hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class TaskGenerator:
    def __init__(self, config, alias_registry, instruction_generator, gold_builder, seed):
        self.config=config; self.aliases=alias_registry; self.instructions=instruction_generator; self.gold=gold_builder; self.rng=random.Random(seed); self.documents_seen=0; self.tasks_seen=0; self.open_headers_emitted=0

    def build(self, source, document, facts):
        by_field=defaultdict(list)
        for fact in facts: by_field[fact.canonical_field].append(fact)
        fields=list(by_field); max_unique=(2**len(fields))-1
        desired=min(int(_weighted(self.rng,self.config["task_count_probabilities"])),max_unique)
        max_open = self.config.get("max_open_headers_per_text", 1)
        if isinstance(max_open, bool) or not isinstance(max_open, int) or max_open < 0:
            raise ValueError("MAX_OPEN_HEADERS_PER_TEXT_INVALID")
        full_only = self.config.get("open_header_full_schema_only", False)
        self.documents_seen += 1
        # 配额按任务数计(每文档多个任务时,文档级配额会让任务级 open 率减半)
        schedule_open = max_open > 0 and desired > 0 and self.config["open_header_ratio"] > 0 and self.open_headers_emitted / max(1, self.tasks_seen + 1) < self.config["open_header_ratio"]
        subsets={}; attempts=0
        while len(subsets)<desired and attempts<200:
            attempts+=1; size=min(int(_weighted(self.rng,self.config["field_count_probabilities"])),len(fields)); subset=tuple(self.rng.sample(fields,size))
            subsets.setdefault(frozenset(subset),subset)
        full_key=frozenset(fields)
        if schedule_open and full_only:
            if full_key not in subsets and len(subsets) >= desired:
                subsets.pop(next(reversed(subsets)))
            full_order=tuple(self.rng.sample(fields,len(fields)))
            subsets[full_key]=full_order
        subsets=list(subsets.values()); self.rng.shuffle(subsets)
        final_count = len(subsets)
        if final_count > desired:
            raise ValueError("TASK_COUNT_QUOTA_EXCEEDED")
        open_used=0; pairs=[]; group_id=_stable_id("grp_",source.source_id,document.canonical_text)
        for subset in subsets:
            header="fixed_header"
            # Header eligibility and per-document cap are configuration-controlled.
            self.tasks_seen += 1
            if schedule_open and open_used < max_open and (not full_only or frozenset(subset) == full_key):
                header="open_header";open_used+=1;self.open_headers_emitted+=1
            selected=[fact for field in subset for fact in by_field[field]]
            language=source.language if self.rng.random()<self.config["instruction_language_ratio"]["source_language"] else ("en" if source.language=="zh" else "zh")
            aliases={field:self.aliases.choose(source.domain,field,language) for field in subset}
            format_weights=self.config.get("output_formats") or self.config.get("serializer_probabilities")
            profile=self.config.get("output_format_profile","mixed")
            if profile=="odie_compatible":
                format_weights={"markdown_table":1.0}
            serializer="columns_rows_json" if len(source.records)>1 and "columns_rows_json" in format_weights else _weighted(self.rng,format_weights)
            selector_fields=self.config.get("target_selector_fields",{}).get(source.domain,())
            task_spec=create_spec(source,selected,subset,aliases,serializer,selector_fields)
            if task_spec.target_selector and any(str(v) not in document.canonical_text for v in task_spec.target_selector.values()):
                task_spec=create_spec(source,selected,subset,aliases,serializer,())
            target = next((r for r in source.records if r.get("_record_key") == task_spec.target_records[0]), {})
            contexts = [r for r in source.records if r is not target]
            selection = SelectorPolicy(self.config.get("selector_policy", "full_selector")).select(task_spec, target, contexts)
            gold,lineage=self.gold.build(selected,aliases,serializer)
            variant=self.rng.randrange(self.instructions.variant_count(header,language))
            intent=self.config.get("open_header_intents",{}).get(source.domain,"operational record")
            if hasattr(self.instructions,"generate"):
                contract=InstructionContract("information_extraction",tuple(subset),aliases,header,serializer,language,source.domain,len(source.records)>1,selection_spec=selection)
                instruction_result=self.instructions.generate(contract,gold_values=(*tuple(fact.value for fact in selected), *task_spec.target_selector.values()),intent=intent,variant_index=variant)
                instruction=instruction_result.instruction
            else:
                instruction_result=None
                instruction=self.instructions.render(header,[aliases[x] for x in subset],language,serializer,intent,len(source.records)>1,variant)
            instruction=scope_instruction(instruction,selection,language)
            if task_spec.target_selector and InstructionValidator().validate(instruction,selection):
                raise ValueError("TASK_SPEC_INSTRUCTION_INVALID")
            task_id=_stable_id("tv_",group_id,list(subset),header,aliases,language,serializer,variant)
            instruction_audit={"fallback_reason":None,"task_builder":"clean","random_seed":self.config["random_seed"],"instruction_variant":variant,"task_spec":task_spec.to_dict()}
            if "selector_policy" in self.config:
                instruction_audit["selection_spec"] = selection.to_dict()
            fallback_used=False
            if instruction_result is not None:
                fallback_used=instruction_result.fallback_used
                fallback_reason = None
                if fallback_used:
                    fallback_reason = "INSTRUCTION_LLM_VALIDATION_FAILED" if instruction_result.attempts else "INSTRUCTION_TEMPLATE_SAFE_MODE"
                instruction_audit.update({"instruction_source":instruction_result.source,"instruction_attempts":instruction_result.attempts,"instruction_style":instruction_result.style,"instruction_validation_status":instruction_result.validation_status,"instruction_validation_errors":list(instruction_result.validation_errors),"instruction_generator_version":instruction_result.generator_version,"fallback_reason":fallback_reason})
            pairs.append(TaskPair(task_id,group_id,source.source_id,source.domain,source.language,language,document.canonical_text,header,list(subset),{aliases[x]:x for x in subset},instruction,serializer,gold,lineage,fallback_used,instruction_audit,document.trace_id))
            task_spec.validate_pair(pairs[-1])
        if len(pairs) != final_count or len(pairs) > desired:
            raise ValueError("TASK_COUNT_QUOTA_EXCEEDED")
        return pairs
