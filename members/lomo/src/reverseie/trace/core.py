from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

STAGES = ("S0_SOURCE", "S1_NORMALIZATION", "S2_FIELD_SELECTION", "S3_LEXICALIZATION", "S4_DISCOURSE", "S5_SURFACE", "S6_BINDING", "S7_JUDGE", "S8_TASK", "S9_PAIR")

def make_trace_id(source_id: str) -> str:
    return "trace_" + hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:24]

@dataclass
class TraceContext:
    trace_id: str
    source_id: str
    domain: str
    language: str
    current_stage: str = "S0_SOURCE"
    group_id: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @classmethod
    def from_source(cls, source) -> "TraceContext":
        return cls(make_trace_id(source.source_id), source.source_id, source.domain, source.language)

@dataclass
class InformationMetric:
    metric_name: str
    stage: str
    value: Any = None
    scope: str = "sample"
    variables: list[str] = field(default_factory=list)
    estimation_method: str = "deterministic"
    sample_size: int | None = None
    available: bool = True
    unavailable_reason: str | None = None
    metric_type: str = "descriptive"
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class TraceDiagnosis:
    anomaly_code: str
    detected_at_stage: str
    suspected_root_stage: str
    severity: str
    evidence: dict[str, Any] = field(default_factory=dict)
    recommended_repair_stage: str | None = None

@dataclass
class RepairRequest:
    trace_id: str
    target_stage: str
    reason: str
    preserve_stages: list[str] = field(default_factory=list)
    rerun_from_stage: str | None = None
    constraints: dict[str, Any] = field(default_factory=dict)

@dataclass
class StageTrace:
    trace_id: str
    source_id: str
    stage: str
    input_refs: list[str] = field(default_factory=list)
    output_refs: list[str] = field(default_factory=list)
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    metrics: list[InformationMetric] = field(default_factory=list)
    status: str = "INFO"
    anomalies: list[str] = field(default_factory=list)
    diagnosis: list[TraceDiagnosis] = field(default_factory=list)
    recommended_repair_stage: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]: return asdict(self)
    def to_json(self) -> str: return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "StageTrace":
        row = dict(value)
        row["metrics"] = [InformationMetric(**x) for x in row.get("metrics", [])]
        row["diagnosis"] = [TraceDiagnosis(**x) for x in row.get("diagnosis", [])]
        return cls(**row)
