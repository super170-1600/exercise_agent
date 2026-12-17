from __future__ import annotations
import re
from copy import deepcopy
from typing import Any
from .gates import GateResult, UniqueGoldGate, fact_grounding_gate, gold_values
from .models import DifficultyArtifact, ValidatedBaseArtifact
from .identity import supervision_identity, validate_identity

def _sentences(text: str) -> list[str]: return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
def _locate(artifact: DifficultyArtifact) -> list[int]:
    sentences = _sentences(artifact.document); result=[]
    for row in artifact.evidence:
        value=str(row.get("value")); result.append(next((i for i,s in enumerate(sentences) if value in s), -1))
    return result

class Operator:
    name = "operator"
    def apply(self, artifact: DifficultyArtifact, **kwargs: Any) -> DifficultyArtifact: raise NotImplementedError

class EvidenceSpreadOperator(Operator):
    name="evidence_spread"
    def apply(self, artifact: DifficultyArtifact, **kwargs: Any) -> DifficultyArtifact:
        before=_locate(artifact); out=artifact.clone(); sentences=_sentences(out.document)
        if len(out.evidence) < 2: raise ValueError("EVIDENCE_SPREAD_REQUIRES_MULTIPLE_TARGETS")
        target_values=[str(r.get("value")) for r in out.evidence]
        target=[s for s in sentences if any(v in s for v in target_values)]; other=[s for s in sentences if s not in target]
        out.document="\n\n".join(target[:1] + other + target[1:])
        after=_locate(out)
        before_distance=max(before)-min(before) if before and min(before)>=0 else 0
        after_distance=max(after)-min(after) if after and min(after)>=0 else 0
        if min(after, default=-1) < 0 or after_distance <= before_distance: raise ValueError("EVIDENCE_STILL_CLUSTERED")
        out.operators_passed.append(self.name); out.metadata["evidence_sentence_ids"]=after; return out

class LongDistanceOperator(Operator):
    name="long_distance"
    def __init__(self, minimum: int=2): self.minimum=minimum
    def apply(self, artifact: DifficultyArtifact, **kwargs: Any) -> DifficultyArtifact:
        out=artifact.clone(); ids=_locate(out)
        if out.metadata.get("filler_only_distance"): raise ValueError("FILLER_ONLY_DISTANCE")
        if min(ids, default=-1)<0 or max(ids)-min(ids)<self.minimum: raise ValueError("REAL_EVIDENCE_DISTANCE_INSUFFICIENT")
        out.metadata.update(max_evidence_sentence_distance=max(ids)-min(ids), evidence_sentence_count=len(set(ids)))
        out.operators_passed.append(self.name); return out

class CandidateDistractorOperator(Operator):
    name="candidate_distractor"
    def apply(self, artifact: DifficultyArtifact, *, distractor: str, passage: str|None=None, **kwargs: Any) -> DifficultyArtifact:
        if distractor in gold_values(artifact.gold): raise ValueError("DISTRACTOR_EQUALS_GOLD")
        out=artifact.clone(); out.document += " " + (passage or f"An earlier provisional entry listed {distractor}, but the report did not adopt it.")
        out.metadata.setdefault("distractors", []).append(distractor); out.metadata.setdefault("competing_valid_answers", [])
        if not UniqueGoldGate().validate(out).passed: raise ValueError("DISTRACTOR_BREAKS_UNIQUE_GOLD")
        out.operators_passed.append(self.name); return out

class MultiRecordComposeOperator(Operator):
    name="multi_record_compose"
    def apply(self, artifact: DifficultyArtifact, *, paired_base: ValidatedBaseArtifact, mode: str, target_anchor: str|None=None, **kwargs: Any) -> DifficultyArtifact:
        paired_base.require_validated()
        if paired_base.domain != artifact.base.domain: raise ValueError("MULTIRECORD_DOMAIN_INCOMPATIBLE")
        out=artifact.clone(); out.document=f"{artifact.document}\n\n{paired_base.canonical_text}"; out.source_ids.append(paired_base.source_id)
        if mode=="single_target_record":
            if not target_anchor or out.document.count(target_anchor)!=1: raise ValueError("TARGET_RECORD_NOT_UNIQUE")
            validate_identity(artifact)
            out.metadata["target_identity"] = supervision_identity(artifact, target_anchor)
            out.instruction=f"For the record identified by {target_anchor}, {artifact.instruction}"
            out.metadata["target_record_unique"]=True
            validate_identity(out)
        elif mode=="multi_record_all":
            out.instruction=f"For each record, {artifact.instruction}"
            rows=[]
            for value in (artifact.gold, paired_base.gold): rows.append(value)
            out.gold=rows; out.evidence += deepcopy(paired_base.evidence); out.base.output_format="json_array"
            out.metadata["gold_transition"]={"before":artifact.gold,"after":deepcopy(out.gold),"source_ids":out.source_ids}
        else: raise ValueError("UNSUPPORTED_TARGET_MODE")
        out.operators_passed.append(self.name); return out

class OpenSchemaInstructionOperator(Operator):
    name="open_schema"
    def apply(self, artifact: DifficultyArtifact, *, instruction: str, canonical_fields: list[str], **kwargs: Any) -> DifficultyArtifact:
        normalized=instruction.lower().replace("_"," ")
        if any(re.search(rf"\b{re.escape(field.lower().replace('_',' '))}\b", normalized) for field in canonical_fields): raise ValueError("CANONICAL_HEADER_LEAK")
        if any(value.lower() in normalized for value in gold_values(artifact.gold)): raise ValueError("ANSWER_VALUE_LEAK")
        if artifact.metadata.get("target_record_unique") and not re.search(r"record|identified|described", instruction, re.I): raise ValueError("TARGET_RECORD_NOT_RECOVERABLE")
        if not instruction.strip(): raise ValueError("SCHEMA_NOT_RECOVERABLE")
        out=artifact.clone(); out.instruction=instruction; out.metadata["open_schema"]=True; out.operators_passed.append(self.name); return out

def validate_step(artifact: DifficultyArtifact) -> GateResult:
    grounding=fact_grounding_gate(artifact)
    if not grounding.passed: return grounding
    unique=UniqueGoldGate().validate(artifact)
    return unique
