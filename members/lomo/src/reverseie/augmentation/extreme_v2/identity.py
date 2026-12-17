"""Fail-closed identity checks for single-target composition."""
from .models import DifficultyArtifact

ERROR = "TARGET_GOLD_IDENTITY_MISMATCH"


def supervision_identity(artifact: DifficultyArtifact, anchor: str) -> dict:
    base = artifact.base
    if len(base.structured_source) != 1 or not base.source_id:
        raise ValueError(ERROR)
    record = base.structured_source[0]
    record_id = record.get("_record_key", record.get("id"))
    if record_id is None or not artifact.evidence:
        raise ValueError(ERROR)
    # An exact source-field surface, never a fuzzy match or a search for Gold.
    if anchor not in [str(v) for k, v in record.items() if not k.startswith("_")]:
        raise ValueError(ERROR)
    if base.canonical_text.count(anchor) != 1:
        raise ValueError(ERROR)
    if artifact.gold != base.gold or artifact.evidence != base.evidence:
        raise ValueError(ERROR)
    fields = {}
    for fact in artifact.evidence:
        field = fact.get("canonical_field", fact.get("field"))
        if str(fact.get("record_key")) != str(record_id):
            raise ValueError(ERROR)
        if field not in record or record[field] != fact.get("value"):
            raise ValueError(ERROR)
        fields[fact.get("surface_field", field)] = fact["value"]
    # This single-record boundary supports the existing structured serializers.
    from reverseie.pairing.serializers import default_registry
    if base.output_format not in default_registry.format_ids:
        raise ValueError(ERROR)
    if default_registry.serialize(base.output_format, list(fields), [fields]) != artifact.gold:
        raise ValueError(ERROR)
    return {"source_id": base.source_id, "target_record_id": str(record_id),
            "gold_source_record_id": str(record_id), "anchor": anchor}


def validate_identity(artifact: DifficultyArtifact) -> None:
    identity = artifact.metadata.get("target_identity")
    if not identity:
        if artifact.metadata.get("target_record_unique"):
            raise ValueError(ERROR)
        return
    if supervision_identity(artifact, identity.get("anchor", "")) != identity:
        raise ValueError(ERROR)
    prefix = f"For the record identified by {identity['anchor']}, "
    instruction = artifact.instruction
    while instruction.startswith(prefix):
        instruction = instruction[len(prefix):]
    if instruction != artifact.base.instruction:
        raise ValueError(ERROR)
