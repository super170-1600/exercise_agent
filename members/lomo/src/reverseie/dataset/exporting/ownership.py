"""Manifest-scoped output ownership. No directory deletion or inferred ownership."""
import json
from pathlib import Path, PureWindowsPath


class OutputOwnership:
    def __init__(self, root, manifest_name, known_paths=()):
        self.root = Path(root).resolve()
        self.manifest_name = manifest_name
        self.known_paths = tuple(str(p).replace("\\", "/") for p in known_paths)

    def path(self, name):
        if (not isinstance(name, str) or not name or "\\" in name or ":" in name
                or PureWindowsPath(name).drive or Path(name).is_absolute()
                or any(p in {"", "..", "."} for p in name.split("/"))):
            raise ValueError("DATA_ASSET_MANIFEST_PATH_INVALID")
        path = self.root / name
        if not path.resolve().is_relative_to(self.root) or path.resolve() == self.root:
            raise ValueError("DATA_ASSET_MANIFEST_PATH_INVALID")
        if path.exists() and not path.is_file():
            raise ValueError("DATA_ASSET_MANIFEST_PATH_INVALID")
        return path

    def preflight(self, planned=(), *, overwrite=False):
        manifest_path = self.path(self.manifest_name)
        old = []
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                old = manifest.get("files")
                if not isinstance(old, list) or len(old) != len(set(old)):
                    raise ValueError()
                for name in old:
                    self.path(name)
                    if name == self.manifest_name:
                        raise ValueError("DATA_ASSET_MANIFEST_PATH_INVALID")
            except (TypeError, AttributeError, json.JSONDecodeError, UnicodeError):
                raise ValueError("DATA_ASSET_MANIFEST_INVALID") from None
            except ValueError as exc:
                if str(exc).startswith("DATA_ASSET_"):
                    raise
                raise ValueError("DATA_ASSET_MANIFEST_OWNERSHIP_MISSING") from None
        existing = manifest_path.exists() or any(self.path(n).exists() for n in self.known_paths)
        if existing and not overwrite:
            raise ValueError("DATA_ASSET_OUTPUT_ALREADY_EXISTS")
        for name in (*self.known_paths, *planned):
            path = self.path(name)
            if path.exists() and (not overwrite or name not in old):
                raise ValueError("DATA_ASSET_OUTPUT_NOT_OWNED")
        return tuple(old)
