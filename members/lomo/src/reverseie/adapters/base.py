from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any

from reverseie.core import CanonicalSample


class BaseTaskAdapter(ABC):
    task_name: str

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}

    @abstractmethod
    def convert(self, raw_sample: dict[str, Any]) -> CanonicalSample | list[CanonicalSample]: ...

    def validate(self, sample: CanonicalSample) -> bool:
        return bool(
            sample.id
            and sample.task == self.task_name
            and sample.source_text.strip()
            and sample.instruction.strip()
            and sample.target is not None
        )

    def convert_many(self, rows: Iterable[dict[str, Any]]) -> list[CanonicalSample]:
        result: list[CanonicalSample] = []
        for row in rows:
            converted = self.convert(row)
            candidates = converted if isinstance(converted, list) else [converted]
            for sample in candidates:
                if not self.validate(sample):
                    raise ValueError(f"Invalid {self.task_name} sample: {sample.id!r}")
                result.append(sample)
        return result
