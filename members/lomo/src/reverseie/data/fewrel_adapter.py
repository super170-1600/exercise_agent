"""Read FewRel relation examples without flattening entity or span structure."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reverseie.core import DataError


@dataclass(frozen=True)
class RelationEntity:
    """One directed relation argument and all of its token mentions."""

    surface: str
    entity_id: str
    mention_spans: list[list[int]]


@dataclass(frozen=True)
class RelationSourceItem:
    """Lossless, generator-independent representation of one FewRel example."""

    source_id: str
    schema_type: str
    tokens: list[str]
    text: str
    head: RelationEntity
    tail: RelationEntity
    relation_id: str
    relation_name: str
    relation_description: str
    provenance: dict[str, Any] = field(default_factory=dict)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DataError(f"FEWREL_FILE_NOT_FOUND:{path}") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DataError(f"FEWREL_JSON_INVALID:{path}") from exc


def _parse_entity(value: Any, tokens: list[str], role: str) -> RelationEntity:
    if not isinstance(value, list) or len(value) != 3:
        raise DataError(f"FEWREL_{role}_STRUCTURE_INVALID")
    surface, entity_id, raw_spans = value
    if not isinstance(surface, str) or not isinstance(entity_id, str):
        raise DataError(f"FEWREL_{role}_IDENTITY_INVALID")
    if not isinstance(raw_spans, list) or not raw_spans:
        raise DataError(f"FEWREL_{role}_SPANS_INVALID")

    spans: list[list[int]] = []
    for raw_span in raw_spans:
        if (
            not isinstance(raw_span, list)
            or not raw_span
            or any(
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                or index >= len(tokens)
                for index in raw_span
            )
        ):
            raise DataError(f"FEWREL_{role}_SPAN_INVALID")
        spans.append(list(raw_span))
    return RelationEntity(surface, entity_id, spans)


def load_fewrel_sources(
    path: str | Path,
    relation_metadata_path: str | Path | None = None,
) -> list[RelationSourceItem]:
    """Load a supervised FewRel JSON file into directed relation source items.

    FewRel stores the relation ID as a top-level mapping key and each relation's
    examples as a list. Entity mention positions are token-index lists, not
    character offsets or ``[start, end)`` pairs.
    """

    source_path = Path(path).resolve()
    metadata_path = (
        Path(relation_metadata_path).resolve()
        if relation_metadata_path is not None
        else source_path.with_name("pid2name.json")
    )
    payload = _read_json(source_path)
    relation_metadata = _read_json(metadata_path)
    if not isinstance(payload, dict):
        raise DataError("FEWREL_SUPERVISED_TOP_LEVEL_MAPPING_REQUIRED")
    if not isinstance(relation_metadata, dict):
        raise DataError("FEWREL_RELATION_METADATA_MAPPING_REQUIRED")

    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    output: list[RelationSourceItem] = []
    for relation_id, examples in payload.items():
        if not isinstance(relation_id, str) or not isinstance(examples, list):
            raise DataError("FEWREL_RELATION_GROUP_INVALID")
        metadata = relation_metadata.get(relation_id)
        if (
            not isinstance(metadata, list)
            or len(metadata) != 2
            or not all(isinstance(value, str) for value in metadata)
        ):
            raise DataError(f"FEWREL_RELATION_METADATA_MISSING:{relation_id}")
        relation_name, relation_description = metadata

        for relation_index, example in enumerate(examples):
            if not isinstance(example, dict):
                raise DataError("FEWREL_EXAMPLE_MAPPING_REQUIRED")
            raw_tokens = example.get("tokens")
            if (
                not isinstance(raw_tokens, list)
                or not raw_tokens
                or not all(isinstance(token, str) for token in raw_tokens)
            ):
                raise DataError("FEWREL_TOKENS_INVALID")
            tokens = list(raw_tokens)
            head = _parse_entity(example.get("h"), tokens, "HEAD")
            tail = _parse_entity(example.get("t"), tokens, "TAIL")
            identity = json.dumps(
                [relation_id, relation_index, example],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            source_id = "fewrel_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
            output.append(
                RelationSourceItem(
                    source_id=source_id,
                    schema_type="entity_relation",
                    tokens=tokens,
                    text=" ".join(tokens),
                    head=head,
                    tail=tail,
                    relation_id=relation_id,
                    relation_name=relation_name,
                    relation_description=relation_description,
                    provenance={
                        "dataset": "FewRel",
                        "source_path": str(source_path),
                        "source_file_sha256": source_hash,
                        "relation_index": relation_index,
                    },
                )
            )
    return output


__all__ = ["RelationEntity", "RelationSourceItem", "load_fewrel_sources"]
