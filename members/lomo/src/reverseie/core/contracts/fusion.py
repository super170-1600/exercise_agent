"""Framework-level Fusion sample contract."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import random
from typing import Any, Mapping, Sequence

from ..schemas import TaskPair
from .task import GoldLineageView


@dataclass(frozen=True)
class SentenceFusionInput:
    """Internal handoff from record rendering to controlled sentence fusion."""

    sentences: tuple[str, ...]
    rendering_mode: str = "controlled_sentence_fusion"
    metadata: dict[str, Any] | None = None

    def __post_init__(self):
        if (self.rendering_mode != "controlled_sentence_fusion" or not self.sentences
                or any(not isinstance(sentence, str) or not sentence.strip()
                       for sentence in self.sentences)):
            raise ValueError("SENTENCE_FUSION_INPUT_INVALID")


@dataclass(frozen=True)
class SentenceFusionResult:
    """Internal controlled prose result; not an exported dataset schema."""

    text: str
    sentence_evidence: tuple[tuple[str, ...], ...]
    metadata: dict[str, Any]

    def __post_init__(self):
        if (not isinstance(self.text, str) or not self.text.strip()
                or not self.sentence_evidence
                or any(not spans or any(not isinstance(span, str) or not span
                                        for span in spans)
                       for spans in self.sentence_evidence)):
            raise ValueError("SENTENCE_FUSION_RESULT_INVALID")


@dataclass(frozen=True)
class CompetitionSentenceFusionInput:
    """Role-free sentence pool rendered through the Base text generator."""

    sentences: tuple[str, ...]
    metadata: dict[str, Any] | None = None

    def __post_init__(self):
        if (not self.sentences or any(
                not isinstance(sentence, str) or not sentence.strip()
                for sentence in self.sentences)):
            raise ValueError("COMPETITION_SENTENCE_FUSION_INPUT_INVALID")


@dataclass(frozen=True)
class CompetitionSentenceFusionResult:
    """Internal result for the C4.2 experimental rendering branch."""

    text: str
    sentence_count: int
    diagnostics: dict[str, Any]

    def __post_init__(self):
        if (not isinstance(self.text, str) or not self.text.strip()
                or not isinstance(self.sentence_count, int)
                or self.sentence_count <= 0):
            raise ValueError("COMPETITION_SENTENCE_FUSION_RESULT_INVALID")


@dataclass(frozen=True)
class FusionLineageView:
    """Read-only access to the existing Fusion ``source_lineage`` mapping."""

    _value: Mapping[str, Any]

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> FusionLineageView:
        return cls(value)

    @property
    def target_records(self) -> Mapping[str, Mapping[str, Any]]:
        return self._value["target_records"]

    @property
    def context_records(self) -> Sequence[Mapping[str, Any]]:
        return self._value["context_records"]

    @property
    def provenance(self) -> Mapping[str, Any]:
        return self._value["provenance"]


@dataclass(frozen=True)
class FusionAuditView:
    """Read-only access to ``TaskPair.audit_metadata['fusion']``."""

    _value: Mapping[str, Any]

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> FusionAuditView:
        return cls(value)

    @property
    def fusion_id(self) -> str | None:
        return self._value.get("fusion_id")


@dataclass(frozen=True)
class FusionContext:
    target_records: dict[str, dict[str, Any]]
    context_records: list[dict[str, Any]]
    selected_fields: tuple[str, ...]
    scenario: str
    source_lineage: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def records(self) -> list[dict[str, Any]]:
        return [*self.target_records.values(), *self.context_records]

    def record_order(
        self, base_task_view_id: str, random_seed: int = 0
    ) -> tuple[int, ...]:
        """Return a stable render order without changing lineage storage order."""
        record_count = len(self.records)
        if record_count <= 1:
            return tuple(range(record_count))
        if len(self.target_records) > 1:
            seed = hashlib.sha256(f"{base_task_view_id}:{random_seed}".encode()).digest()
            order = list(range(record_count))
            random.Random(int.from_bytes(seed, "big")).shuffle(order)
            return tuple(order)
        digest = hashlib.sha256(base_task_view_id.encode("utf-8")).digest()
        target_position = (
            int.from_bytes(digest[:8], "big") + random_seed
        ) % record_count
        order = list(range(1, record_count))
        order.insert(target_position, 0)
        return tuple(order)

    def ordered_records(
        self, record_order: Sequence[int]
    ) -> list[dict[str, Any]]:
        """Project selected records into an already-decided render order."""
        records = self.records
        if sorted(record_order) != list(range(len(records))):
            raise ValueError("FUSION_RECORD_ORDER_INVALID")
        return [records[index] for index in record_order]

    def validate_pair(self, pair: TaskPair) -> None:
        lineage = GoldLineageView.from_sequence(pair.gold_lineage)
        if not self.target_records or not self.selected_fields:
            raise ValueError("FUSION_CONTEXT_EMPTY")
        multi = len(self.target_records) > 1 or len({f.record_key for f in lineage}) > 1
        if multi:
            from reverseie.supervision.target_validation import validate_target_supervision
            validate_target_supervision(pair, self.target_records, self.context_records)
        if "task_spec" in pair.audit_metadata:
            from reverseie.task import TaskSpecification

            spec = TaskSpecification.from_pair(pair)
            spec.validate_pair(pair, self.target_records)
            if spec.target_selectors:
                from .selection import full_selection
                full_selection(spec).validate_targets(self.target_records, self.context_records)
                if not {c.field for c in full_selection(spec).all_constraints} <= set(self.selected_fields):
                    raise ValueError("FUSION_SELECTOR_FIELD_MISSING")
            elif multi and self.context_records:
                raise ValueError("SELECTION_ALL_RECORDS_WITH_DISTRACTORS")
            if multi:
                from reverseie.task import InstructionValidator
                if InstructionValidator().validate(pair.instruction, spec):
                    raise ValueError("FUSION_INSTRUCTION_NOT_TARGET_SCOPED")
        elif multi and self.context_records:
            raise ValueError("SELECTION_SPEC_REQUIRED")
        if any(
            field not in row
            for row in self.records
            for field in self.selected_fields
        ):
            raise ValueError("FUSION_SELECTED_FIELD_MISSING")
        if not pair.gold_lineage:
            raise ValueError("FUSION_REQUIRES_GOLD_LINEAGE")
        if set(self.target_records) != {
            fact.record_key for fact in lineage
        }:
            raise ValueError("FUSION_TARGET_RECORD_SET_CHANGED")
        for fact in lineage:
            row = self.target_records.get(fact.record_key)
            if (
                row is None
                or fact.canonical_field not in self.selected_fields
            ):
                raise ValueError("FUSION_TARGET_FACT_MISSING")
            if row[fact.canonical_field] != fact.value:
                raise ValueError("FUSION_TARGET_FACT_CHANGED")

    @property
    def target_record_keys(self):
        return tuple(self.target_records)

    @property
    def distractor_record_keys(self):
        return tuple(row.get("_record_key", f"context:{index}") for index, row in enumerate(self.context_records))

    def cells(
        self,
        pair: TaskPair,
        record_order: Sequence[int] | None = None,
    ) -> list[list[tuple[str, str, str]]]:
        """Use target evidence verbatim so Gold lineage stays valid."""
        surfaces = {
            (fact.record_key, fact.canonical_field): fact.evidence
            for fact in GoldLineageView.from_sequence(pair.gold_lineage)
        }
        keys = [
            *self.target_records,
            *[None for _ in self.context_records],
        ]
        aliases = {
            canonical: surface
            for surface, canonical in pair.surface_schema.items()
        }
        rows = list(zip(keys, self.records))
        if record_order is not None:
            if sorted(record_order) != list(range(len(rows))):
                raise ValueError("FUSION_RECORD_ORDER_INVALID")
            rows = [rows[index] for index in record_order]
        return [
            [
                (
                    field,
                    aliases.get(field, field),
                    str(surfaces.get((key, field), row[field])),
                )
                for field in self.selected_fields
            ]
            for key, row in rows
        ]


@dataclass(frozen=True)
class FusionSample:
    """Shared Fusion output before positive and negative supervision."""

    fusion_id: str
    base_task_view_id: str
    input_text: str
    source_lineage: dict[str, Any]
    fusion_method: str
    fusion_scenario: str
    selected_fields: tuple[str, ...]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return the existing Python mapping representation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> FusionSample:
        """Build the contract from a mapping, including parsed JSON objects."""
        return cls(
            fusion_id=value["fusion_id"],
            base_task_view_id=value["base_task_view_id"],
            input_text=value["input_text"],
            source_lineage=deepcopy(value["source_lineage"]),
            fusion_method=value["fusion_method"],
            fusion_scenario=value["fusion_scenario"],
            selected_fields=tuple(value["selected_fields"]),
            metadata=deepcopy(value["metadata"]),
        )

    def to_json_dict(self) -> dict[str, Any]:
        """Return the mapping shape produced by a JSON round trip."""
        value = self.to_dict()
        value["selected_fields"] = list(self.selected_fields)
        return value

    @classmethod
    def from_json_dict(cls, value: Mapping[str, Any]) -> FusionSample:
        """Build the contract from a decoded JSON object."""
        return cls.from_dict(value)

    @property
    def lineage(self) -> FusionLineageView:
        return FusionLineageView.from_mapping(self.source_lineage)

    def context(self) -> FusionContext:
        """Return the legacy FusionContext view used by supervision checks."""
        lineage = self.lineage
        return FusionContext(
            deepcopy(lineage.target_records),
            deepcopy(lineage.context_records),
            self.selected_fields,
            self.fusion_scenario,
            deepcopy(lineage.provenance),
        )
