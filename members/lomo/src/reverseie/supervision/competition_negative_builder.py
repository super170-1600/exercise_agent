"""Competition-grounded output corruptions for a fixed Fusion input."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from typing import Any

from reverseie.core import Fact
from reverseie.core.contracts import (
    CompetitionNegativeProvenance,
    CompetitionNegativeValidation,
    FusionAuditView,
    FusionSample,
    NegativeSample,
    TaskPair,
)
from reverseie.pairing.serializers import default_registry
from reverseie.quality import EvidenceChecker
from .validation import validate_supervision


class CompetitionAwareNegativeBuilder:
    """Build N1/N2/N3 answers from candidates already present in C4.2 text."""

    _binding_priority = (
        "stock_code", "product_description", "unit_price_gbp", "quantity",
        "invoice_number", "customer_id", "country",
    )

    def build(self, sample: FusionSample, positive: TaskPair) -> list[NegativeSample]:
        audit = FusionAuditView.from_mapping(positive.audit_metadata.get("fusion", {}))
        if positive.canonical_text != sample.input_text or audit.fusion_id != sample.fusion_id:
            raise ValueError("NEGATIVE_POSITIVE_INPUT_MISMATCH")
        if sample.base_task_view_id != positive.task_view_id:
            raise ValueError("FUSION_BASE_PAIR_MISMATCH")
        _, schema, rows = validate_supervision(sample, positive)
        if len(rows) != 1:
            raise ValueError("COMPETITION_NEGATIVE_REQUIRES_SINGLE_TARGET_ROW")
        target_record_id = next(iter(sample.lineage.target_records))
        checker = EvidenceChecker()
        results: list[NegativeSample] = []
        seen: set[str] = set()

        candidates = []
        for index, record in enumerate(sample.lineage.context_records):
            grounded = {}
            for surface, field in schema.items():
                if field not in record or record[field] is None:
                    continue
                value = record[field]
                if type(value) is not type(rows[0].get(surface)):
                    continue
                if value == rows[0].get(surface):
                    continue
                fact = Fact("candidate", str(index), field, value, str(value))
                if checker.is_supported(sample.input_text, fact):
                    grounded[surface] = value
            if grounded:
                candidates.append((index, record, grounded))
        if not candidates:
            return []

        candidates.sort(key=lambda item: (-len(item[2]), item[0]))
        context_index, competition, grounded = candidates[0]
        competition_id = str(competition.get("_record_key", context_index))

        def emit(negative_type: str, changed_rows: list[dict[str, Any]],
                 corrupted_surfaces: list[str], replacement: dict[str, Any]) -> None:
            output = default_registry.serialize(positive.serializer, schema, changed_rows)
            fingerprint = json.dumps(output, ensure_ascii=False, sort_keys=True)
            if output == positive.gold_answer or fingerprint in seen:
                return
            provenance = CompetitionNegativeProvenance(
                negative_type=negative_type,
                target_record_id=str(target_record_id),
                competition_record_id=competition_id,
                corrupted_fields=tuple(schema[surface] for surface in corrupted_surfaces),
                gold_values={schema[surface]: deepcopy(rows[0][surface])
                             for surface in corrupted_surfaces},
                replacement_values={schema[surface]: deepcopy(value)
                                    for surface, value in replacement.items()},
            )
            validation = self._validate(
                positive, output, schema, changed_rows, provenance, competition,
                sample.input_text, checker,
            )
            if not validation.valid:
                return
            seen.add(fingerprint)
            identity = json.dumps(
                [sample.fusion_id, negative_type, output],
                ensure_ascii=False, sort_keys=True,
            )
            change = {
                **provenance.to_dict(),
                "context_row_index": context_index,
                "fusion_id": sample.fusion_id,
                "reason": self._reason(negative_type),
                "validation_result": validation.to_dict(),
            }
            results.append(NegativeSample(
                instruction=positive.instruction,
                input=sample.input_text,
                output=deepcopy(output),
                gold_output=deepcopy(positive.gold_answer),
                error_type=negative_type,
                strategy="competition_aware",
                difficulty="uncalibrated",
                generation_reason=change["reason"],
                changes=[change],
                source_id=positive.source_id,
                positive_pair_id=positive.task_view_id,
                negative_id="neg_" + sha256(identity.encode()).hexdigest()[:24],
                serializer=positive.serializer,
                difficulty_basis="not_measured",
            ))

        changed = deepcopy(rows)
        for surface, value in grounded.items():
            changed[0][surface] = deepcopy(value)
        emit("competition_candidate_replacement", changed, list(grounded), grounded)

        binding_surface = next(
            (surface for field in self._binding_priority
             for surface, canonical in schema.items()
             if canonical == field and surface in grounded),
            next(iter(grounded)),
        )
        changed = deepcopy(rows)
        changed[0][binding_surface] = deepcopy(grounded[binding_surface])
        emit("competition_binding_corruption", changed, [binding_surface],
             {binding_surface: grounded[binding_surface]})

        if len(schema) > 1:
            omission_surface = next(
                (surface for field in reversed(self._binding_priority)
                 for surface, canonical in schema.items() if canonical == field),
                next(reversed(schema)),
            )
            changed = deepcopy(rows)
            changed[0][omission_surface] = None
            emit("competition_target_omission", changed, [omission_surface], {})
        return results

    @staticmethod
    def _validate(positive, output, schema, rows, provenance, competition,
                  text, checker) -> CompetitionNegativeValidation:
        replacements_grounded = all(
            field in competition
            and competition[field] == value
            and checker.is_supported(
                text, Fact("candidate", provenance.competition_record_id,
                           field, value, str(value)))
            for field, value in provenance.replacement_values.items()
        )
        if not provenance.replacement_values:
            replacements_grounded = bool(competition)
        aliases = {canonical: surface for surface, canonical in schema.items()}
        target_changed = all(
            aliases[field] in rows[0]
            and rows[0].get(aliases[field]) != provenance.gold_values[field]
            for field in provenance.corrupted_fields
        )
        schema_valid = (
            default_registry.serialize(positive.serializer, schema, rows) == output
            and set(rows[0]) == set(schema)
        )
        return CompetitionNegativeValidation(
            negative_difference=output != positive.gold_answer,
            competition_grounding=replacements_grounded,
            target_corruption=target_changed,
            schema_compatibility=schema_valid,
        )

    @staticmethod
    def _reason(negative_type: str) -> str:
        return {
            "competition_candidate_replacement":
                "Replace target values with a coherent candidate from a rendered competition record.",
            "competition_binding_corruption":
                "Keep the target answer while binding one field to a rendered competition value.",
            "competition_target_omission":
                "Omit one target value in a passage that contains grounded competition candidates.",
        }[negative_type]
