from __future__ import annotations

import hashlib
import json
from pathlib import Path

from reverseie.data.maven_adapter import load_maven_sources, sample_maven_sources


DATA_PATH = Path("data/source/external_ie/raw/event/train.jsonl")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_random_ten_events_have_valid_triggers_stable_ids_and_lineage():
    before = _sha256(DATA_PATH)
    sample = sample_maven_sources(DATA_PATH, count=10, seed=42)
    repeated = sample_maven_sources(DATA_PATH, count=10, seed=42)

    assert len(sample) == 10
    assert [item.source_id for item in sample] == [item.source_id for item in repeated]
    for item in sample:
        assert item.schema_type == "event"
        assert item.document_text
        assert item.event_type
        assert item.source_lineage["document_id"] == item.document_id
        assert item.source_lineage["event_id"] == item.event_id
        assert item.source_lineage["mention_id"] == item.mention_id
        start, end = item.trigger_span
        assert 0 <= start < end <= len(item.sentence_tokens)
        assert " ".join(item.sentence_tokens[start:end]).casefold() == item.trigger.casefold()
        assert item.offsets["trigger"] == item.trigger_span
        # MAVEN event detection files contain no annotated arguments. The
        # adapter represents that source fact explicitly rather than inventing any.
        assert item.arguments == {"event": [], "mention": []}
    assert _sha256(DATA_PATH) == before


def test_optional_event_and_mention_arguments_are_lossless(tmp_path):
    event_argument = {"role": "Agent", "text": "Alice", "offset": [0, 1]}
    mention_argument = {"role": "Place", "text": "Paris", "offset": [3, 4]}
    document = {
        "title": "example",
        "id": "doc-1",
        "content": [{
            "sentence": "Alice arrived in Paris",
            "tokens": ["Alice", "arrived", "in", "Paris"],
        }],
        "events": [{
            "id": "event-1",
            "type": "Arriving",
            "type_id": 1,
            "arguments": [event_argument],
            "mention": [{
                "id": "mention-1",
                "trigger_word": "arrived",
                "sent_id": 0,
                "offset": [1, 2],
                "arguments": [mention_argument],
            }],
        }],
        "negative_triggers": [],
    }
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(document) + "\n", encoding="utf-8")

    item = load_maven_sources(path)[0]

    assert item.arguments["event"] == [event_argument]
    assert item.arguments["mention"] == [mention_argument]
    assert item.offsets["event_arguments"] == [[0, 1]]
    assert item.offsets["mention_arguments"] == [[3, 4]]
