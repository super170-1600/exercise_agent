"""Check indexed record evidence independently of its narrative position."""
from reverseie.core import Fact
from reverseie.quality.evidence_checker import EvidenceChecker


def validate_record_evidence(pair, context, text, metadata):
    evidence = metadata.get("record_evidence")
    order = metadata.get("record_evidence_order")
    if evidence is None or order is None:
        raise ValueError("FUSION_RECORD_EVIDENCE_REQUIRED")
    if (not isinstance(order, (list, tuple)) or sorted(order) != list(range(len(context.records)))
            or not isinstance(evidence, (list, tuple)) or len(evidence) != len(order)):
        raise ValueError("FUSION_RECORD_EVIDENCE_IDENTITY_INVALID")
    records, cells = context.ordered_records(order), context.cells(pair, order)
    checker = EvidenceChecker()
    for index, (spans, row) in enumerate(zip(evidence, cells)):
        spans = [spans] if isinstance(spans, str) else spans
        if not isinstance(spans, (list, tuple)) or not spans or any(
                not isinstance(span, str) or not span or span not in text for span in spans):
            raise ValueError("FUSION_EVIDENCE_SPAN_INVALID")
        for field, _, surface in row:
            if not checker.is_supported(" ".join(spans), Fact("record", str(order[index]), field,
                                                             records[index][field], surface)):
                raise ValueError("FUSION_FIELD_EVIDENCE_MISSING")
