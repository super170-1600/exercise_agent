"""Run bookkeeping around entry points; no generation or export decisions."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import hashlib
import inspect
import json
import logging
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import yaml
from reverseie.config.loader import load_experiment_config, experiment_config_override
from reverseie.core.exceptions import ConfigurationError

_active = ContextVar("reverseie_recorded_run", default=False)
_run_metadata = ContextVar("reverseie_run_metadata", default=None)


def record_provider_identity(provider):
    """Record resolved connection identity only; never credential values."""
    metadata = _run_metadata.get()
    if metadata is not None:
        metadata["provider_identity"] = {
            "provider": provider["provider"], "model": provider["model"],
            "base_url": provider["endpoint"], "credential_env": provider["api_key_env"],
        }


_SECRET_KEYS = {"api_key", "password", "secret", "token", "access_token", "authorization"}


def snapshot_config(value):
    """Remove resolution directives and redact literal credentials, not env names."""
    if isinstance(value, dict):
        return {k: "<redacted>" if str(k).lower() in _SECRET_KEYS else snapshot_config(v)
                for k, v in value.items() if k not in {"includes", "extends"}}
    if isinstance(value, list):
        return [snapshot_config(v) for v in value]
    return value


def _git(path):
    result = {"git_commit": None, "git_dirty": None, "git_diff_sha256": None}
    try:
        def git(*args):
            return subprocess.run(["git", "-C", str(path), *args], capture_output=True,
                                  timeout=3, check=True).stdout
        result["git_commit"] = git("rev-parse", "HEAD").decode().strip()
        result["git_dirty"] = bool(git("status", "--porcelain"))
        result["git_diff_sha256"] = hashlib.sha256(git("diff", "HEAD")).hexdigest()
    except (OSError, subprocess.SubprocessError):
        pass
    return result


def validate_experiment(config):
    experiment = config.get("experiment", {})
    if not isinstance(experiment, dict):
        raise ConfigurationError("EXPERIMENT_MAPPING_REQUIRED")
    if experiment.get("definition_status") == "unresolved":
        raise ConfigurationError("EXPERIMENT_DEFINITION_UNRESOLVED: supply the historical configuration/command before running")
    if not isinstance(config.get("augmentation", {}), dict):
        raise ConfigurationError("AUGMENTATION_MAPPING_REQUIRED")
    if any(config.get("augmentation", {}).get(k, False) for k in ("target_complexity", "background", "competition")):
        raise ConfigurationError("EXPERIMENT_RUNNER_MAPPING_REQUIRED")
    name = experiment.get("name")
    if name is not None and (not isinstance(name, str) or not name or name in {".", ".."} or any(c in name for c in '/\\:')):
        raise ConfigurationError("EXPERIMENT_NAME_MUST_BE_PATH_COMPONENT")


@contextmanager
def record_run(config, config_path, output_root, *, arguments=None):
    """Write sidecars; retain earlier runs without changing artifact filenames."""
    if _active.get():
        yield {}
        return
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid4().hex[:8]
    record_dir = root
    if any((root / name).exists() for name in ("config.yaml", "metadata.json", "metrics.json", "logs")):
        record_dir = root / "runs" / run_id
    record_dir.mkdir(parents=True, exist_ok=True)
    (record_dir / "logs").mkdir(exist_ok=True)
    config_path = Path(config_path).resolve() if config_path else None
    resolved = snapshot_config(config)
    config_text = yaml.safe_dump(resolved, allow_unicode=True, sort_keys=False)
    (record_dir / "config.yaml").write_text(config_text, encoding="utf-8")
    metadata = {
        "experiment_name": config.get("experiment", {}).get("name") or (config_path.stem if config_path else "run"),
        "timestamp": datetime.now(timezone.utc).isoformat(), "run_id": run_id,
        "config_path": str(config_path) if config_path else None,
        "config_sha256": hashlib.sha256(config_text.encode()).hexdigest(),
        "config_source_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest() if config_path and config_path.is_file() else None,
        "working_directory": str(Path.cwd()), "python_version": sys.version,
        "output_root": str(root.resolve()), "arguments": snapshot_config(arguments or {}),
        "status": "running", **_git(Path.cwd()),
    }
    def write_metadata():
        (record_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_metadata()
    metrics = {}
    logger = logging.getLogger("reverseie")
    handler = logging.FileHandler(record_dir / "logs" / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    handler.emit(logging.LogRecord("reverseie", logging.INFO, "", 0, "Run started", (), None))
    token = _active.set(True)
    metadata_token = _run_metadata.set(metadata)
    try:
        yield metrics
        metadata["status"] = "completed"
    except BaseException as exc:
        metadata.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        _active.reset(token)
        _run_metadata.reset(metadata_token)
        handler.emit(logging.LogRecord("reverseie", logging.INFO, "", 0, "Run " + metadata["status"], (), None))
        logger.removeHandler(handler)
        handler.close()
        metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        (record_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        write_metadata()


def record_configured_run(function=None, *, preflight=None):
    """Preserve the old callable signature and capture actual CLI overrides."""
    if function is None:
        return lambda target: record_configured_run(target, preflight=preflight)
    signature = inspect.signature(function)
    @wraps(function)
    def wrapped(*args, **kwargs):
        if _active.get():
            return function(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        path = bound.arguments["config_path"]
        config = load_experiment_config(path)
        validate_experiment(config)
        arguments = {k: str(v) if isinstance(v, Path) else v for k, v in bound.arguments.items()
                     if isinstance(v, (str, int, float, bool, Path)) or v is None}
        output = bound.arguments.get("output_root") or config.get("output_root")
        if output is None and bound.arguments.get("output_path"):
            p = Path(bound.arguments["output_path"])
            output = p.parent / (p.stem + "_run")
        if output is None:
            output = Path(config.get("output", {}).get("directory", "outputs")) / config.get("experiment", {}).get("name", Path(path).stem)
        config["output_root"] = str(output)
        config["runtime_arguments"] = arguments
        if preflight is not None:
            preflight(config, bound.arguments)
        with record_run(config, path, output, arguments=arguments) as metrics:
            with experiment_config_override(path, config):
                result = function(*args, **kwargs)
            if isinstance(result, dict):
                metrics.update(result)
            return result
    return wrapped
