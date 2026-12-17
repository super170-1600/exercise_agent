from __future__ import annotations

import warnings

from reverseie.core import CanonicalSample
from reverseie.dataset.formatter import TuluFormatter
from reverseie.dataset.mixer import MixerConfig, TaskMixer
from reverseie.adapters import get_task


TASKS = ("ondemand", "ner", "relation", "event", "event_argument")


def test_canonical_and_all_registered_adapters():
    for task in TASKS:
        raw = {
            "id": "1", "text": "Ada works at Example Corp.",
            "instruction": f"Run {task}.", "target": {"answer": task},
            "domain": "news", "original_dataset": "fixture",
        }
        sample = get_task(task)().convert(raw)
        assert isinstance(sample, CanonicalSample)
        assert get_task(task)().validate(sample)
        assert sample.task == task and sample.domain == "news"
        assert sample.metadata["original_dataset"] == "fixture"


def test_mixer_ratio_is_exact_for_available_data_and_reproducible():
    samples = []
    counts = {"ondemand": 60, "ner": 10, "relation": 10, "event": 10, "event_argument": 10}
    for task, count in counts.items():
        for index in range(count):
            samples.append(CanonicalSample(str(index), task, "text", "instruction", "answer"))
    config = MixerConfig.from_dict({"mode": "ratio", "seed": 7, "total": 100, "tasks": {k: v / 100 for k, v in counts.items()}})
    first, stats = TaskMixer(config).mix(samples)
    second, _ = TaskMixer(config).mix(samples)
    assert stats["selected"] == counts
    assert [x.task + x.id for x in first] == [x.task + x.id for x in second]


def test_mixer_count_warns_and_never_repeats():
    samples = [CanonicalSample(str(i), "ner", "text", "instruction", []) for i in range(3)]
    with warnings.catch_warnings(record=True) as caught:
        mixed, stats = TaskMixer(MixerConfig.from_dict({"mode": "count", "tasks": {"ner": 5}})).mix(samples)
    assert len(mixed) == 3 and len({id(x) for x in mixed}) == 3
    assert stats["shortages"]["ner"]["available"] == 3 and caught


def test_formatter_emits_supported_tulu_records():
    sample = CanonicalSample("1", "ner", "Ada works here.", "Find entities.", [{"text": "Ada"}])
    row = TuluFormatter("messages", "You extract information.").format(sample)
    assert [message["role"] for message in row["messages"]] == ["system", "user", "assistant"]
    assert row["messages"][-1]["content"] == '[{"text": "Ada"}]'
    flat = TuluFormatter("prompt_completion").format(sample)
    assert set(flat) == {"prompt", "completion"}
