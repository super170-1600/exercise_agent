from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from typing import Any, get_args, get_origin, get_type_hints


def _type_schema(annotation: Any) -> dict[str, Any]:
    if annotation is Any:
        return {}
    origin = get_origin(annotation)
    if origin is list:
        return {"type": "array", "items": _type_schema(get_args(annotation)[0])}
    if origin is dict:
        return {"type": "object"}
    if origin is not None and type(None) in get_args(annotation):
        variants = [_type_schema(value) for value in get_args(annotation) if value is not type(None)]
        return {"anyOf": variants + [{"type": "null"}]}
    if annotation is str:
        return {"type": "string"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if is_dataclass(annotation):
        return dataclass_json_schema(annotation)
    return {}


def dataclass_json_schema(model: type) -> dict[str, Any]:
    hints = get_type_hints(model)
    properties = {item.name: _type_schema(hints[item.name]) for item in fields(model)}
    required = [item.name for item in fields(model) if item.default is MISSING and item.default_factory is MISSING]
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


@dataclass(frozen=True)
class SourceItem:
    source_id: str
    domain: str
    language: str
    records: list[dict[str, Any]]
    provenance: dict[str, Any] = field(default_factory=dict)
    trace_id: str | None = None


@dataclass(frozen=True)
class Fact:
    fact_id: str
    record_key: str
    canonical_field: str
    value: Any
    evidence: str
    semantic_type: str = "string"

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        return dataclass_json_schema(cls)


@dataclass(frozen=True)
class GenerationResult:
    canonical_text: str
    facts: list[Fact]

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        schema = dataclass_json_schema(cls)
        schema["properties"]["canonical_text"]["minLength"] = 1
        return schema


@dataclass(frozen=True)
class FieldBinding:
    record_key: str
    canonical_field: str
    source_value: Any
    status: str
    evidence: str | None = None
    reason: str | None = None
    fact_id: str | None = None


@dataclass(frozen=True)
class GeneratedDocument:
    source_id: str
    canonical_text: str
    facts: list[Fact]
    field_bindings: list[FieldBinding] = field(default_factory=list)
    quality_audit: dict[str, Any] = field(default_factory=dict)
    trace_id: str | None = None
    generation_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskPair:
    task_view_id: str
    group_id: str
    source_id: str
    domain: str
    language: str
    instruction_language: str
    canonical_text: str
    header_type: str
    selected_canonical_fields: list[str]
    surface_schema: dict[str, str]
    instruction: str
    serializer: str
    gold_answer: Any
    gold_lineage: list[dict[str, Any]]
    instruction_fallback_used: bool = False
    audit_metadata: dict[str, Any] = field(default_factory=dict)
    trace_id: str | None = None
    header_mode: str | None = None
    output_format: str | None = None
    serializer_id: str | None = None
    pair_gate_status: str | None = None
    rejection_reason: list[str] = field(default_factory=list)

    def __post_init__(self):
        # Target cardinality is independent of how many fields are extracted.
        self.audit_metadata = dict(self.audit_metadata)
        self.audit_metadata["pair_type"] = (
            "single_target" if self.gold_lineage and all(f.get("record_key") is not None for f in self.gold_lineage) and len({f["record_key"] for f in self.gold_lineage}) == 1 else "multi_target"
        )
        self.header_mode = self.header_mode or self.header_type.removesuffix("_header")
        self.output_format = self.output_format or self.serializer
        self.serializer_id = self.serializer_id or self.serializer

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
