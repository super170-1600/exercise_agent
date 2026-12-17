from dataclasses import replace

import pytest

from reverseie.augmentation.fusion import StructuredCodeFusion, build_context
from reverseie.augmentation.fusion.validation import FusionValidator
from reverseie.core import Fact, GeneratedDocument
from reverseie.core.contracts import (
    TaskPair,
    ValidationIssue,
    ValidationResult,
)
from reverseie.quality import EvidenceChecker, TextValidator
from reverseie.supervision.validation import (
    supervision_validation_result,
    validate_supervision,
)


def fixture():
    rows = [
        {"name": "Alice", "age": 31},
        {"name": "Bob", "age": 32},
    ]
    pair = TaskPair(
        task_view_id="pair1",
        group_id="group1",
        source_id="source1",
        domain="people",
        language="en",
        instruction_language="en",
        canonical_text="Alice is 31 years old.",
        header_type="fixed_header",
        selected_canonical_fields=["age"],
        surface_schema={"age": "age"},
        instruction="Extract age for Alice as JSON.",
        serializer="direct_json_object",
        gold_answer={"age": 31},
        gold_lineage=[
            {
                "record_key": "r1",
                "canonical_field": "age",
                "surface_field": "age",
                "value": 31,
                "evidence": "31",
            }
        ],
    )
    context = build_context(
        pair,
        rows,
        {"r1": rows[0]},
        selected_fields=("name", "age"),
        scenario="row_competition",
        entity_fields=("name",),
    )
    return pair, context


def test_validation_result_represents_pass_errors_and_warnings():
    passed = ValidationResult.from_codes(warnings=("TEXT_TOO_SHORT",))
    assert passed.passed
    assert passed.errors == ()
    assert passed.warning_codes == ("TEXT_TOO_SHORT",)
    assert passed.warnings[0].message == "TEXT_TOO_SHORT"

    failed = ValidationResult.from_codes(errors=("EMPTY_TEXT",))
    assert not failed.passed
    assert failed.error_codes == ("EMPTY_TEXT",)
    assert failed.errors[0] == ValidationIssue(
        code="EMPTY_TEXT", message="EMPTY_TEXT"
    )


def test_quality_adapters_preserve_existing_outputs_and_details():
    document = GeneratedDocument("s1", "Short text.", [])
    validator = TextValidator({"min_text_characters": 20})
    assessment = validator.assess(document, "en")
    result = validator.validation_result(document, "en")
    assert result.passed
    assert result.warning_codes == tuple(assessment["warnings"])
    assert result.metadata["assessment"] == assessment

    fact = Fact("f1", "r1", "age", 31, "31")
    unsupported = GeneratedDocument("s1", "Alice is absent.", [fact])
    accepted, rejected = EvidenceChecker().supported(unsupported)
    evidence_result = EvidenceChecker().validation_result(unsupported)
    assert not evidence_result.passed
    assert evidence_result.error_codes == ("GOLD_TEXT_MISMATCH",)
    assert evidence_result.errors[0].details == rejected[0]
    assert evidence_result.metadata == {
        "accepted": accepted,
        "rejected": rejected,
    }


def test_fusion_adapter_preserves_qc_and_exception_format():
    pair, context = fixture()
    sample = StructuredCodeFusion().generate(pair, context)
    validator = FusionValidator()

    result = validator.validation_result(pair, sample.input_text)
    assert result.passed
    assert validator.validate(pair, sample.input_text) == result.metadata["qc"]

    failed = validator.validation_result(pair, "No target value is present.")
    assert not failed.passed
    assert failed.error_codes == ("FUSION_GOLD_EVIDENCE_MISSING",)
    with pytest.raises(
        ValueError,
        match="^FUSION_QC_FAILED:FUSION_GOLD_EVIDENCE_MISSING$",
    ):
        validator.validate(pair, "No target value is present.")


def test_supervision_adapter_preserves_payload_and_expected_error():
    pair, context = fixture()
    sample = StructuredCodeFusion().generate(pair, context)

    direct = validate_supervision(sample, pair)
    passed = supervision_validation_result(sample, pair)
    assert passed.passed
    assert passed.metadata["context"] == direct[0]
    assert passed.metadata["schema"] == direct[1]
    assert passed.metadata["rows"] == direct[2]

    missing = replace(sample, input_text="No target value is present.")
    failed = supervision_validation_result(missing, pair)
    assert not failed.passed
    assert failed.error_codes == ("FUSION_TARGET_EVIDENCE_MISSING",)
    with pytest.raises(ValueError, match="^FUSION_TARGET_EVIDENCE_MISSING$"):
        validate_supervision(missing, pair)


@pytest.mark.parametrize(
    "error",
    [ValueError("UNEXPECTED_PROGRAMMING_VALUE"), RuntimeError("RUNTIME")],
)
def test_supervision_adapter_does_not_hide_unexpected_errors(
    monkeypatch, error
):
    import reverseie.supervision.validation as validation_module

    pair, context = fixture()
    sample = StructuredCodeFusion().generate(pair, context)

    def fail(sample, pair):
        raise error

    monkeypatch.setattr(validation_module, "validate_supervision", fail)
    with pytest.raises(type(error), match=str(error)):
        validation_module.supervision_validation_result(sample, pair)
