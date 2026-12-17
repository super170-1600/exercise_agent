"""Contracts attached to generated data assets at the output boundary."""
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class GeneratedDataAssetMetadata:
    """Output-only identity and lineage; training settings do not belong here."""

    sample_id: str
    asset_type: str
    subtype: str | None
    source_dataset: str | None
    source_table: str | None
    generation_stage: str
    parent_sample_id: str | None
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
