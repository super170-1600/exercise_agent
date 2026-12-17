from __future__ import annotations

from .sample import CanonicalSample


def canonical_from_dict(data: dict) -> CanonicalSample:
    """Deserialize the canonical interchange format without task-specific logic."""
    return CanonicalSample(**data)
