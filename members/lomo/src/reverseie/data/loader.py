from __future__ import annotations

import json
from pathlib import Path

from reverseie.core import ConfigurationError, SourceItem


def load_sources(path: str | Path, *, config_name: str = "<unspecified>") -> list[SourceItem]:
    requested = str(path)
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ConfigurationError(
            f"SOURCE_FILE_NOT_FOUND: requested={requested}; resolved={path}; config={config_name}"
        )
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        records = item.get("records") or [item.get("record", {})]
        rows.append(SourceItem(str(item["source_id"]), item["domain"], item.get("language", "en"), records, item.get("provenance", {})))
    return rows
