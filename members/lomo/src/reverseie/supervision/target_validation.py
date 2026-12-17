"""Record-key-based coverage, exclusion and binding checks for Fusion Gold."""
from collections import Counter
import json

from reverseie.pairing.serializers import default_registry


def _serialized_rows(serializer, schema, rows):
    if not rows:
        return []
    output = default_registry.serialize(serializer, schema, rows)
    return _output_rows(serializer, output)


def _output_rows(serializer, output):
    if serializer == "markdown_table":
        if not isinstance(output, str) or not default_registry.validate(serializer, output):
            raise ValueError("SUPERVISION_GOLD_LINEAGE_CONFLICT")
        return output.splitlines()[2:]
    if serializer == "columns_rows_json":
        if not isinstance(output, dict) or not isinstance(output.get("rows"), list):
            raise ValueError("SUPERVISION_GOLD_LINEAGE_CONFLICT")
        return [json.dumps(row, sort_keys=True, ensure_ascii=False) for row in output["rows"]]
    raise ValueError("FUSION_SERIALIZER_REQUIRES_SINGLE_TARGET:" + serializer)


def validate_target_supervision(pair, targets, distractors):
    """Validate each (record_key, field), then the serialized row multiset.

    Identical projected rows are counted with multiplicity. Distractors with
    identical selected values do not cause false leakage when lineage is target-only.
    """
    if not targets:
        raise ValueError("FUSION_CONTEXT_EMPTY")
    fields = pair.selected_canonical_fields
    aliases = {canonical: surface for surface, canonical in pair.surface_schema.items()}
    if set(aliases) != set(fields) or len(aliases) != len(pair.surface_schema):
        raise ValueError("FUSION_TARGET_BINDING_MISMATCH")
    keys = {fact["record_key"] for fact in pair.gold_lineage}
    if keys - set(targets):
        raise ValueError("FUSION_DISTRACTOR_LEAKAGE")
    if set(targets) - keys:
        raise ValueError("FUSION_TARGET_COVERAGE_INCOMPLETE")
    seen = set()
    for fact in pair.gold_lineage:
        key, field = fact["record_key"], fact["canonical_field"]
        if (key, field) in seen or field not in fields:
            raise ValueError("FUSION_TARGET_BINDING_MISMATCH")
        seen.add((key, field))
        if (fact["surface_field"] != aliases[field] or field not in targets[key]
                or fact["value"] != targets[key][field]
                or type(fact["value"]) is not type(targets[key][field])):
            raise ValueError("FUSION_TARGET_BINDING_MISMATCH")
    if seen != {(key, field) for key in targets for field in fields}:
        raise ValueError("FUSION_TARGET_COVERAGE_INCOMPLETE")
    if len(targets) == 1:
        return
    schema = {aliases[field]: field for field in fields}
    expected_rows = [{aliases[field]: row[field] for field in fields} for row in targets.values()]
    expected = Counter(_serialized_rows(pair.serializer, schema, expected_rows))
    actual = Counter(_output_rows(pair.serializer, pair.gold_answer))
    distractor_rows = [{aliases[field]: row.get(field) for field in fields} for row in distractors]
    forbidden = set(_serialized_rows(pair.serializer, schema, distractor_rows))
    surplus = actual - expected
    if set(surplus) & forbidden:
        raise ValueError("FUSION_DISTRACTOR_LEAKAGE")
    if sum(actual.values()) < len(targets):
        raise ValueError("FUSION_TARGET_COVERAGE_INCOMPLETE")
    if actual != expected:
        raise ValueError("FUSION_TARGET_BINDING_MISMATCH")
    expected_output = default_registry.serialize(pair.serializer, schema, expected_rows)
    if pair.serializer == "columns_rows_json":
        if set(pair.gold_answer) != {"columns", "rows"} or pair.gold_answer["columns"] != list(schema):
            raise ValueError("SUPERVISION_GOLD_LINEAGE_CONFLICT")
    elif pair.gold_answer.splitlines()[:2] != expected_output.splitlines()[:2]:
        raise ValueError("SUPERVISION_GOLD_LINEAGE_CONFLICT")
