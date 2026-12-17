"""Public structured-table ingestion, normalization and audit.

This subpackage downloads public structured datasets (UCI ML Repository),
stores them under ``data/tables/public/<key>/``, and produces deterministic
``source_manifest.json`` + ``schema_report.json`` artifacts for the downstream
``FoundationBase_6K_Diverse`` data-generation phase.

It does **not** generate any IE training samples, call any LLM API, or touch
the frozen training / ODIE protocol. It only prepares raw-table input assets.
"""

from .registry import PUBLIC_TABLES, get_spec, iter_specs

__all__ = [
    "PUBLIC_TABLES",
    "get_spec",
    "iter_specs",
]
