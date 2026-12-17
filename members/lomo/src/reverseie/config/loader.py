from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
import warnings

from reverseie.core.exceptions import ConfigurationError


_override = ContextVar("reverseie_config_override", default=None)


@contextmanager
def experiment_config_override(path: str | Path, values: dict[str, Any]):
    """Pass resolved CLI overrides through old path-based APIs in this context only."""
    token = _override.set((Path(path).resolve(), deepcopy(values)))
    try:
        yield
    finally:
        _override.reset(token)


@dataclass(frozen=True)
class PipelineConfig:
    values: dict[str, Any]
    path: Path

    def __getitem__(self, key: str) -> Any:
        return self.values[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)


def find_repository_root(start: str | Path) -> Path:
    """Find the ReverseIE repository containing a configuration path."""
    resolved = Path(start).expanduser().resolve()
    search_from = resolved if resolved.is_dir() else resolved.parent
    for candidate in (search_from, *search_from.parents):
        if (
            (candidate / "pyproject.toml").is_file()
            and (candidate / "src" / "reverseie").is_dir()
        ):
            return candidate
    raise ConfigurationError(f"REPOSITORY_ROOT_NOT_FOUND:{start}")


def _mapping(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ConfigurationError(f"CONFIG_MAPPING_REQUIRED:{path}")
    return value


def merge_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep merge mappings; replace lists/scalars including null; never mutate."""
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _resolve(path: Path, stack: tuple[Path, ...]) -> dict[str, Any]:
    if path in stack:
        raise ConfigurationError("CONFIG_INHERITANCE_CYCLE:" + " -> ".join(map(str, (*stack, path))))
    try:
        local = _mapping(path)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"CONFIG_READ_FAILED:{path}") from exc
    parents = local.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, list) or any(not isinstance(p, str) or not p for p in parents):
        raise ConfigurationError(f"CONFIG_EXTENDS_LIST_REQUIRED:{path}")
    result: dict[str, Any] = {}
    for parent in parents:
        result = merge_config(result, _resolve((path.parent / parent).resolve(), (*stack, path)))
    # Legacy includes replace local sections. New overrides belong in children.
    includes = local.get("includes", {})
    if not isinstance(includes, dict):
        raise ConfigurationError(f"CONFIG_INCLUDES_MAPPING_REQUIRED:{path}")
    for key, filename in includes.items():
        if not isinstance(filename, str):
            raise ConfigurationError(f"CONFIG_INCLUDE_PATH_REQUIRED:{path}:{key}")
        local[key] = _resolve((path.parent / filename).resolve(), (*stack, path))
    return merge_config(result, local)


def load_experiment_config(path: str | Path) -> dict[str, Any]:
    """Resolve explicit inheritance without implicit defaults or environment expansion.

    Include/extends paths are declaration-relative. Runtime data/output paths
    retain historical working-directory semantics for compatibility.
    """
    override = _override.get()
    if override is not None and override[0] == Path(path).expanduser().resolve():
        values = deepcopy(override[1])
    else:
        values = _resolve(Path(path).expanduser().resolve(), ())
    if "negative_generation" in values:
        raise ConfigurationError("NEGATIVE_GENERATION_RETIRED: Base Negative is retired; remove or migrate negative_generation; use PostFusionWorkflow and supervision builders.")
    generation = values.get("generation", {})
    task = values.get("task", values)
    if isinstance(task, dict) and "fixed_header_ratio" in task:
        warnings.warn("fixed_header_ratio is deprecated and ignored; use open_header_ratio only.", FutureWarning, stacklevel=2)
        task.pop("fixed_header_ratio")
    if isinstance(generation, dict) and not isinstance(generation.get("fep_mode", "off"), str):
        raise ConfigurationError("FEP_MODE_MUST_BE_STRING")
    return values


def load_config(path: str | Path) -> PipelineConfig:
    """Compatibility wrapper for existing .values/.path callers."""
    config_path = Path(path).expanduser().resolve()
    return PipelineConfig(load_experiment_config(config_path), config_path)
