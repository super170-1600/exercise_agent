"""Read-only views over the existing TaskPair gold lineage mappings."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, overload


@dataclass(frozen=True)
class GoldLineageEntryView:
    """Read-only access to one existing ``TaskPair.gold_lineage`` entry."""

    _value: Mapping[str, Any]

    @classmethod
    def from_mapping(
        cls, value: Mapping[str, Any]
    ) -> GoldLineageEntryView:
        return cls(value)

    @property
    def record_key(self) -> str:
        return self._value["record_key"]

    @property
    def canonical_field(self) -> str:
        return self._value["canonical_field"]

    @property
    def surface_field(self) -> str:
        return self._value["surface_field"]

    @property
    def value(self) -> Any:
        return self._value["value"]

    @property
    def evidence(self) -> str:
        return self._value["evidence"]


@dataclass(frozen=True)
class GoldLineageView(Sequence[GoldLineageEntryView]):
    """Read-only sequence access to existing gold lineage dictionaries."""

    _entries: Sequence[Mapping[str, Any]]

    @classmethod
    def from_sequence(
        cls, entries: Sequence[Mapping[str, Any]]
    ) -> GoldLineageView:
        return cls(entries)

    def __len__(self) -> int:
        return len(self._entries)

    @overload
    def __getitem__(self, index: int) -> GoldLineageEntryView: ...

    @overload
    def __getitem__(
        self, index: slice
    ) -> tuple[GoldLineageEntryView, ...]: ...

    def __getitem__(
        self, index: int | slice
    ) -> GoldLineageEntryView | tuple[GoldLineageEntryView, ...]:
        if isinstance(index, slice):
            return tuple(
                GoldLineageEntryView.from_mapping(entry)
                for entry in self._entries[index]
            )
        return GoldLineageEntryView.from_mapping(self._entries[index])

    def __iter__(self) -> Iterator[GoldLineageEntryView]:
        return (
            GoldLineageEntryView.from_mapping(entry)
            for entry in self._entries
        )


@dataclass(frozen=True)
class TaskEvidence:
    """Read-only evidence projection for text-quality analysis."""
    canonical_text: str
    gold_lineage: list[dict[str, Any]]
