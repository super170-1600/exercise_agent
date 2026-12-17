"""Streaming adapter for MAVEN event detection data."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from reverseie.core import DataError


@dataclass(frozen=True)
class EventSourceItem:
    """One MAVEN event mention with document and source lineage."""

    source_id: str
    schema_type: str
    document_id: str
    document_title: str
    document_text: str
    event_id: str
    event_type: str
    event_type_id: int | str | None
    mention_id: str
    trigger: str
    trigger_span: list[int]
    sentence_index: int
    sentence_text: str
    sentence_tokens: list[str]
    arguments: dict[str, list[Any]]
    offsets: dict[str, Any]
    source_lineage: dict[str, Any] = field(default_factory=dict)


def _resolve_files(path: str | Path) -> list[Path]:
    source = Path(path).resolve()
    if source.is_file():
        return [source]
    if source.is_dir():
        files = [candidate for name in ("train.jsonl", "valid.jsonl")
                 if (candidate := source / name).is_file()]
        if files:
            return files
        raise DataError(f"MAVEN_JSONL_NOT_FOUND:{source}")
    raise DataError(f"MAVEN_PATH_NOT_FOUND:{source}")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _arguments(value: Any, scope: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise DataError(f"MAVEN_{scope}_ARGUMENTS_LIST_REQUIRED")
    return copy.deepcopy(value)


def _argument_offsets(arguments: list[Any]) -> list[Any]:
    return [copy.deepcopy(argument.get("offset"))
            for argument in arguments
            if isinstance(argument, dict) and "offset" in argument]


def _document_text(content: list[dict[str, Any]]) -> str:
    sentences = []
    for sentence in content:
        value = sentence.get("sentence")
        if not isinstance(value, str):
            raise DataError("MAVEN_SENTENCE_TEXT_INVALID")
        sentences.append(value)
    return "\n".join(sentences)


def iter_maven_sources(path: str | Path) -> Iterator[EventSourceItem]:
    """Yield one source item per annotated event mention.

    MAVEN trigger offsets are token-based half-open intervals within the
    sentence selected by ``sent_id``.
    """

    for source_path in _resolve_files(path):
        source_hash = _file_sha256(source_path)
        split = source_path.stem
        try:
            handle = source_path.open(encoding="utf-8")
        except OSError as exc:
            raise DataError(f"MAVEN_FILE_READ_FAILED:{source_path}") from exc
        with handle:
            for document_line, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    document = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DataError(f"MAVEN_JSON_INVALID:{source_path}:{document_line}") from exc
                if not isinstance(document, dict):
                    raise DataError("MAVEN_DOCUMENT_MAPPING_REQUIRED")
                document_id = document.get("id")
                title = document.get("title", "")
                content = document.get("content")
                events = document.get("events")
                if not isinstance(document_id, str) or not isinstance(title, str):
                    raise DataError("MAVEN_DOCUMENT_IDENTITY_INVALID")
                if not isinstance(content, list) or not isinstance(events, list):
                    raise DataError("MAVEN_DOCUMENT_STRUCTURE_INVALID")
                full_text = _document_text(content)

                for event_index, event in enumerate(events):
                    if not isinstance(event, dict):
                        raise DataError("MAVEN_EVENT_MAPPING_REQUIRED")
                    event_id = event.get("id")
                    event_type = event.get("type")
                    mentions = event.get("mention")
                    if (not isinstance(event_id, str)
                            or not isinstance(event_type, str)
                            or not isinstance(mentions, list)):
                        raise DataError("MAVEN_EVENT_STRUCTURE_INVALID")
                    event_arguments = _arguments(event.get("arguments"), "EVENT")

                    for mention_index, mention in enumerate(mentions):
                        if not isinstance(mention, dict):
                            raise DataError("MAVEN_MENTION_MAPPING_REQUIRED")
                        mention_id = mention.get("id")
                        trigger = mention.get("trigger_word")
                        sentence_index = mention.get("sent_id")
                        raw_span = mention.get("offset")
                        if (not isinstance(mention_id, str)
                                or not isinstance(trigger, str)
                                or isinstance(sentence_index, bool)
                                or not isinstance(sentence_index, int)
                                or sentence_index < 0
                                or sentence_index >= len(content)):
                            raise DataError("MAVEN_MENTION_IDENTITY_INVALID")
                        if (not isinstance(raw_span, list)
                                or len(raw_span) != 2
                                or any(isinstance(index, bool) or not isinstance(index, int)
                                       for index in raw_span)):
                            raise DataError("MAVEN_TRIGGER_SPAN_INVALID")
                        start, end = raw_span
                        sentence = content[sentence_index]
                        tokens = sentence.get("tokens")
                        if (not isinstance(tokens, list)
                                or not all(isinstance(token, str) for token in tokens)
                                or start < 0 or end <= start or end > len(tokens)):
                            raise DataError("MAVEN_TRIGGER_SPAN_OUT_OF_RANGE")
                        located_trigger = " ".join(tokens[start:end])
                        if located_trigger.casefold() != trigger.casefold():
                            raise DataError(
                                f"MAVEN_TRIGGER_TEXT_MISMATCH:{document_id}:{mention_id}"
                            )
                        mention_arguments = _arguments(
                            mention.get("arguments"), "MENTION"
                        )
                        identity = json.dumps(
                            [document_id, event_id, mention_id, event_type, raw_span],
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        source_id = "maven_" + hashlib.sha256(
                            identity.encode("utf-8")
                        ).hexdigest()[:32]
                        yield EventSourceItem(
                            source_id=source_id,
                            schema_type="event",
                            document_id=document_id,
                            document_title=title,
                            document_text=full_text,
                            event_id=event_id,
                            event_type=event_type,
                            event_type_id=event.get("type_id"),
                            mention_id=mention_id,
                            trigger=trigger,
                            trigger_span=list(raw_span),
                            sentence_index=sentence_index,
                            sentence_text=sentence["sentence"],
                            sentence_tokens=list(tokens),
                            arguments={
                                "event": event_arguments,
                                "mention": mention_arguments,
                            },
                            offsets={
                                "trigger": list(raw_span),
                                "event_arguments": _argument_offsets(event_arguments),
                                "mention_arguments": _argument_offsets(mention_arguments),
                            },
                            source_lineage={
                                "dataset": "MAVEN",
                                "source_path": str(source_path),
                                "source_file_sha256": source_hash,
                                "split": split,
                                "document_line": document_line,
                                "document_id": document_id,
                                "event_index": event_index,
                                "event_id": event_id,
                                "mention_index": mention_index,
                                "mention_id": mention_id,
                            },
                        )


def load_maven_sources(
    path: str | Path, limit: int | None = None
) -> list[EventSourceItem]:
    if limit is not None and limit < 0:
        raise ValueError("MAVEN_LIMIT_NONNEGATIVE_REQUIRED")
    output = []
    for item in iter_maven_sources(path):
        output.append(item)
        if limit is not None and len(output) >= limit:
            break
    return output


def sample_maven_sources(
    path: str | Path, count: int, seed: int = 42
) -> list[EventSourceItem]:
    """Reservoir-sample event mentions without loading the corpus into memory."""

    if count <= 0:
        raise ValueError("MAVEN_SAMPLE_COUNT_POSITIVE_REQUIRED")
    rng = random.Random(seed)
    sample: list[EventSourceItem] = []
    for index, item in enumerate(iter_maven_sources(path)):
        if index < count:
            sample.append(item)
            continue
        replacement = rng.randint(0, index)
        if replacement < count:
            sample[replacement] = item
    if len(sample) < count:
        raise DataError("MAVEN_SAMPLE_COUNT_EXCEEDS_CORPUS")
    return sample


__all__ = [
    "EventSourceItem",
    "iter_maven_sources",
    "load_maven_sources",
    "sample_maven_sources",
]
