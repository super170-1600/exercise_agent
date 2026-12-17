import random
from collections import Counter
from pathlib import Path

import pytest
import yaml

from reverseie.core import SourceItem, GeneratedDocument, Fact
from reverseie.pairing.tasks import TaskGenerator, AliasRegistry, InstructionGenerator, GoldBuilder
from reverseie.config.loader import load_experiment_config


def build(seed=0, fields=6, **overrides):
    config = yaml.safe_load((Path(__file__).parents[2] / "configs/models/task.yaml").read_text(encoding="utf8"))
    config.update(overrides)
    desired = int(random.Random(seed).choices(list(config["task_count_probabilities"]), weights=list(config["task_count_probabilities"].values()))[0])
    record = {"_record_key": "r", **{f"f{i}": f"value{i}" for i in range(fields)}}
    facts = [Fact(str(i), "r", f"f{i}", f"value{i}", f"f{i} is value{i}") for i in range(fields)]
    source = SourceItem("audit", "finance", "en", [record])
    document = GeneratedDocument("audit", ". ".join(f.evidence for f in facts), facts)
    generator = TaskGenerator(config, AliasRegistry({}, seed), InstructionGenerator(), GoldBuilder(), seed)
    return desired, generator.build(source, document, facts)


def test_1000_seed_distribution():
    desired_counts, final_counts = Counter(), Counter()
    for seed in range(1000):
        desired, pairs = build(seed)
        desired_counts[desired] += 1
        final_counts[len(pairs)] += 1
        assert len(pairs) == desired
        assert len([p for p in pairs if p.header_type == "open_header"]) == 1
        assert all(len(p.selected_canonical_fields) == 6 for p in pairs if p.header_type == "open_header")
    assert desired_counts == final_counts
    assert final_counts == {1: 167, 2: 295, 3: 346, 4: 192}


def test_full_schema_replaces_within_four_quota():
    _, pairs = build(task_count_probabilities={4: 1}, field_count_probabilities={1: 1})
    assert len(pairs) == 4
    assert sorted(len(p.selected_canonical_fields) for p in pairs) == [1, 1, 1, 6]


@pytest.mark.parametrize("cap", [0, 1, 2])
def test_open_cap_and_non_full_mode(cap):
    _, pairs = build(task_count_probabilities={4: 1}, field_count_probabilities={1: 1},
                     max_open_headers_per_text=cap, open_header_full_schema_only=False)
    assert len(pairs) == 4
    assert sum(p.header_type == "open_header" for p in pairs) == cap
    assert all(len(p.selected_canonical_fields) == 1 for p in pairs)


@pytest.mark.parametrize("fields", [0, 1, 2])
def test_small_schema_unique_limit(fields):
    _, pairs = build(fields=fields, task_count_probabilities={4: 1})
    subsets = [frozenset(p.selected_canonical_fields) for p in pairs]
    assert len(subsets) == len(set(subsets))
    assert len(pairs) <= min(4, 2**fields - 1)


def test_legacy_ratio_warned_and_removed(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("task:\n  fixed_header_ratio: 0.76\n  open_header_ratio: 0.30\n")
    with pytest.warns(FutureWarning, match="deprecated"):
        config = load_experiment_config(path)
    assert config["task"] == {"open_header_ratio": .30}


def test_unreachable_subset_sizes_keep_bounded_degradation():
    _, pairs = build(fields=2, task_count_probabilities={4: 1}, field_count_probabilities={2: 1})
    assert len(pairs) == 1
