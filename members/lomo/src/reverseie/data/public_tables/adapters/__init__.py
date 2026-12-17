"""Dataset-specific download/parse adapters for the public-table pipeline.

Each adapter turns a raw UCI archive into verbatim ``(header, rows)`` plus the
raw files it downloaded. Adapters exist only for datasets the standard
``fetch_ucirepo`` path cannot import (their ``data_url`` is absent), keeping
the per-dataset quirks out of a single monolithic downloader.
"""

from __future__ import annotations

from ._util import AdapterResult
from .aaai_2014 import run as _aaai
from .beijing_air_quality import run as _beijing
from .clickstream import run as _clickstream

ADAPTERS = {
    "aaai_2014": _aaai,
    "beijing_air_quality": _beijing,
    "clickstream": _clickstream,
}


def get_adapter(name: str):
    if name not in ADAPTERS:
        raise KeyError(f"unknown adapter {name!r}; available: {sorted(ADAPTERS)}")
    return ADAPTERS[name]


__all__ = ["ADAPTERS", "AdapterResult", "get_adapter"]
