"""Guard fixed repository artifact directories during in-process Python tests.

pytest tmp_path and system temporary directories are allowed. This Python audit
hook does not intercept writes performed by external subprocesses.
"""
import os
from pathlib import Path
import sys

import pytest


_REPOSITORY = Path(__file__).resolve().parents[1]
_ARTIFACT_ROOTS = tuple(
    _REPOSITORY / name
    for name in ("outputs", "runs", ".local", "logs", "checkpoints", "models")
)
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_guard = {"enabled": False}


def _reject_repository_write(event, args):
    if not _guard["enabled"]:
        return
    if event == "open":
        path, mode, flags = args
        if not ((flags or 0) & _WRITE_FLAGS or
                isinstance(mode, str) and any(c in mode for c in "wax+")):
            return
        paths = (path,)
    elif event in {"os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.truncate"}:
        paths = args[:1]
    elif event in {"os.rename", "os.link", "os.symlink"}:
        paths = args[:2]
    else:
        return
    for path in paths:
        if isinstance(path, (str, bytes, os.PathLike)):
            resolved = Path(os.fsdecode(path)).resolve()
            if any(resolved == root or root in resolved.parents for root in _ARTIFACT_ROOTS):
                raise AssertionError(
                    f"Test attempted {event} inside repository: {resolved}; use tmp_path"
                )


sys.addaudithook(_reject_repository_write)


@pytest.fixture(autouse=True)
def repository_write_guard():
    """Protect fixed artifact directories while test fixtures and tests run."""
    _guard["enabled"] = True
    try:
        yield
    finally:
        _guard["enabled"] = False

from public_inputs import pytest_collection_modifyitems
