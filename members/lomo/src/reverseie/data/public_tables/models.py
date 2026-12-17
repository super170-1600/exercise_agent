"""Data models for the public-table ingestion pipeline.

Pure dataclasses, no ML / LLM dependencies. Serialized to JSON via
``dataclasses.asdict``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DatasetSpec:
    """Declarative registry entry for one public dataset."""

    key: str
    uci_id: int
    domain: str
    name: str
    recommended_sample_cap: int = 150
    # Adapter to use when ``fetch_ucirepo`` cannot import the dataset (data_url
    # absent). ``None`` means the standard ucimlrepo path.
    adapter: str | None = None


@dataclass
class FileEntry:
    path: str
    sha256: str
    bytes: int


@dataclass
class ColumnDetail:
    name: str
    original_name: str
    dtype: str
    missing_count: int
    missing_ratio: float
    unique_count: int
    example_values: list


@dataclass
class SourceManifest:
    dataset_key: str
    dataset_name: str
    domain: str
    provider: str
    uci_id: int
    source_url: str
    license: str
    license_text: str | None
    downloaded_at: str
    raw_rows: int
    raw_columns: int
    normalized_rows: int
    normalized_columns: int
    recommended_sample_cap: int
    schema_fingerprint: str
    files: list[FileEntry] = field(default_factory=list)
    column_mapping: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class SchemaReport:
    dataset_key: str
    rows: int
    columns: int
    columns_detail: list[ColumnDetail] = field(default_factory=list)
    candidate_identifier_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    numeric_columns: list[str] = field(default_factory=list)
    datetime_columns: list[str] = field(default_factory=list)
    high_cardinality_columns: list[str] = field(default_factory=list)
    low_cardinality_columns: list[str] = field(default_factory=list)
    possible_grouping_columns: list[str] = field(default_factory=list)
    possible_selector_columns: list[str] = field(default_factory=list)


@dataclass
class DownloadResult:
    key: str
    uci_id: int
    status: str  # SUCCESS | SKIP | FAILED | CORRUPTED
    error: str | None = None
    exception_type: str | None = None
    rows: int | None = None
    columns: int | None = None
    license: str | None = None
