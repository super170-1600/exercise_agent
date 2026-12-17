from __future__ import annotations

import json
import random
from pathlib import Path

from reverseie.data.fewrel_adapter import load_fewrel_sources


DATA_PATH = Path(
    "data/source/external_ie/raw/re/fewrel_official/data/train_wiki.json"
)


def _random_ten_with_multiple_mentions(items):
    rng = random.Random(42)
    multiple_mentions = [
        item
        for item in items
        if len(item.head.mention_spans) > 1 or len(item.tail.mention_spans) > 1
    ]
    chosen_multi = rng.choice(multiple_mentions)
    remainder = rng.sample([item for item in items if item != chosen_multi], 9)
    sample = remainder + [chosen_multi]
    rng.shuffle(sample)
    return sample


def test_random_ten_preserve_relation_direction_and_all_mentions():
    items = load_fewrel_sources(DATA_PATH)
    source = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    sample = _random_ten_with_multiple_mentions(items)

    assert len(sample) == 10
    assert any(
        len(item.head.mention_spans) > 1 or len(item.tail.mention_spans) > 1
        for item in sample
    )
    for item in sample:
        assert item.schema_type == "entity_relation"
        raw = source[item.relation_id][item.provenance["relation_index"]]
        assert item.head.surface == raw["h"][0]
        assert item.head.entity_id == raw["h"][1]
        assert item.head.mention_spans == raw["h"][2]
        assert item.tail.surface == raw["t"][0]
        assert item.tail.entity_id == raw["t"][1]
        assert item.tail.mention_spans == raw["t"][2]
        assert item.tokens == raw["tokens"]
        assert item.text == " ".join(raw["tokens"])

        for entity in (item.head, item.tail):
            for span in entity.mention_spans:
                assert span
                assert all(0 <= index < len(item.tokens) for index in span)


def test_relation_metadata_is_preserved():
    item = load_fewrel_sources(DATA_PATH)[0]

    assert item.relation_id == "P931"
    assert item.relation_name == "place served by transport hub"
    assert item.relation_description.startswith("territorial entity")
    assert item.head.entity_id == "Q1331049"
    assert item.tail.entity_id == "Q3056359"
