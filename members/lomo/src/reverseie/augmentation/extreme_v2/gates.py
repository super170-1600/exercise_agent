from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Any
from .models import DifficultyArtifact
from .identity import validate_identity

@dataclass(frozen=True)
class GateResult:
    passed: bool; reason: str = "PASS"; details: dict[str, Any] | None = None

def gold_values(gold: Any) -> list[str]:
    if isinstance(gold, dict) and "rows" in gold: return [str(v) for row in gold["rows"] for v in row]
    if isinstance(gold, dict): return [str(v) for v in gold.values()]
    if isinstance(gold, list): return [str(v) for row in gold for v in (row.values() if isinstance(row, dict) else [row])]
    return [str(gold)]

class UniqueGoldGate:
    def validate(self, artifact: DifficultyArtifact) -> GateResult:
        try:
            validate_identity(artifact)
        except ValueError as exc:
            return GateResult(False, str(exc))
        missing = [v for v in gold_values(artifact.gold) if v not in artifact.document]
        competitors = list(artifact.metadata.get("competing_valid_answers") or [])
        if missing: return GateResult(False, "GOLD_NOT_GROUNDED", {"missing": missing})
        if competitors or not artifact.metadata.get("target_record_unique", True) or not artifact.metadata.get("temporal_final_unique", True):
            return GateResult(False, "MULTIPLE_VALID_ANSWERS", {"competing_valid_answers": competitors})
        return GateResult(True, details={"competing_valid_answers": []})

class TaskContractGate:
    def validate(self, artifact: DifficultyArtifact) -> GateResult:
        try:
            validate_identity(artifact)
        except ValueError as exc:
            return GateResult(False, str(exc))
        gold_multi = isinstance(artifact.gold, list) or (isinstance(artifact.gold, dict) and "rows" in artifact.gold)
        instruction_multi = bool(re.search(r"\b(for each|for every|all records|both records)\b", artifact.instruction, re.I))
        serializer_multi = artifact.base.output_format in {"columns_rows_json", "json_array", "multi_row"}
        details = {"instruction_cardinality": "multi" if instruction_multi else "single", "gold_cardinality": "multi" if gold_multi else "single", "serializer_cardinality": "multi" if serializer_multi else "single"}
        return GateResult(len(set(details.values())) == 1, "PASS" if len(set(details.values())) == 1 else "TASK_CONTRACT_CARDINALITY_MISMATCH", details)

def fact_grounding_gate(artifact: DifficultyArtifact) -> GateResult:
    missing = [str(row.get("value")) for row in artifact.evidence if str(row.get("value")) not in artifact.document]
    return GateResult(not missing, "PASS" if not missing else "EVIDENCE_NOT_GROUNDED", {"missing": missing})
