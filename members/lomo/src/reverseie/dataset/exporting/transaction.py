"""Small exception-safe filesystem transaction for declared export files.

Single-writer only. Individual replaces are atomic, the multi-file commit is not
reader-isolated or crash-safe. Backups are prepared before touching final files.
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import tempfile

from .ownership import OutputOwnership


@dataclass
class ExportPlan:
    ownership: OutputOwnership
    contents: dict[str, str]
    manifest: dict
    overwrite: bool = False


def _stage_file(path: Path, content: str) -> None:
    path.write_bytes(content.encode("utf-8"))


def _install(source: Path, destination: Path) -> None:
    os.replace(source, destination)


def _before_stale_cleanup() -> None:
    """Private commit seam: manifests and new assets are now installed."""


def _validate(plans, staged):
    for plan in plans:
        root = plan.ownership
        for name, content in plan.contents.items():
            if staged[root.path(name)].read_bytes() != content.encode("utf-8"):
                raise ValueError("DATA_ASSET_STAGE_INVALID")
        manifest_path = root.path(root.manifest_name)
        if json.loads(staged[manifest_path].read_text(encoding="utf-8")) != plan.manifest:
            raise ValueError("DATA_ASSET_STAGE_MANIFEST_INVALID")
        for name in plan.manifest["files"]:
            destination = root.path(name)
            if destination not in staged and not destination.is_file():
                raise ValueError("DATA_ASSET_MANIFEST_FILE_MISSING")


def commit_export(plans: list[ExportPlan]) -> None:
    """Preflight all roots, stage all bytes/backups, validate, then commit.

On an ordinary failure rollback restores every touched file, including stale
files. If the filesystem also prevents rollback, retain recovery copies and
raise DATA_ASSET_ROLLBACK_FAILED rather than destroy the remaining backups.
"""
    writes, manifests, stale = {}, [], set()
    owners = {}
    # No files or directories are created until all plans pass preflight.
    for plan in plans:
        owner = plan.ownership
        old = owner.preflight(plan.contents, overwrite=plan.overwrite)
        declared = plan.manifest.get("files")
        if not isinstance(declared, list) or len(declared) != len(set(declared)):
            raise ValueError("DATA_ASSET_MANIFEST_INVALID")
        if not set(plan.contents) <= set(declared):
            raise ValueError("DATA_ASSET_PLAN_INVALID")
        if owner.manifest_name in declared or owner.manifest_name in plan.contents:
            raise ValueError("DATA_ASSET_PLAN_INVALID")
        for name in declared:
            owner.path(name)
            if name not in plan.contents and name not in old:
                raise ValueError("DATA_ASSET_PLAN_INVALID")
        contents = dict(plan.contents)
        contents[owner.manifest_name] = json.dumps(plan.manifest, ensure_ascii=False, indent=2) + "\n"
        for name, content in contents.items():
            destination = owner.path(name)
            if destination in writes:
                raise ValueError("DATA_ASSET_PLAN_PATH_CONFLICT")
            for parent in destination.parents:
                if parent.exists() and not parent.is_dir():
                    raise ValueError("DATA_ASSET_PLAN_PATH_CONFLICT")
            writes[destination] = content
            owners[destination] = owner
        manifests.append(owner.path(owner.manifest_name))
        stale.update(owner.path(name) for name in set(old) - set(declared))
    if stale & writes.keys():
        raise ValueError("DATA_ASSET_PLAN_PATH_CONFLICT")
    all_paths = set(writes) | stale
    for path in all_paths:
        if any(parent in all_paths for parent in path.parents):
            raise ValueError("DATA_ASSET_PLAN_PATH_CONFLICT")

    workspaces, staged, backups, touched, created_dirs = [], {}, {}, [], []
    temporary_files = []
    rollback_failed = False
    try:
        # Each destination root gets a unique staging directory on its filesystem.
        roots = {}
        for owner in (plan.ownership for plan in plans):
            enclosing = min((p.ownership.root for p in plans
                             if owner.root.is_relative_to(p.ownership.root)), key=lambda p: len(p.parts))
            parent = enclosing.parent
            while not parent.exists():
                parent = parent.parent
            filesystem_root = owner.root
            while not filesystem_root.exists():
                filesystem_root = filesystem_root.parent
            if filesystem_root.stat().st_dev != parent.stat().st_dev:
                parent = filesystem_root
            workspace = Path(tempfile.mkdtemp(prefix=".reverseie-export-", dir=parent))
            workspaces.append(workspace)
            roots[owner.root] = workspace
        for index, (destination, content) in enumerate(writes.items()):
            workspace = roots[owners[destination].root]
            path = workspace / f"new-{index}"
            staged[destination] = path
            temporary_files.append(path)
            _stage_file(path, content)
        for index, destination in enumerate(sorted(all_paths)):
            if destination.exists():
                owner = max((plan.ownership for plan in plans
                             if destination.is_relative_to(plan.ownership.root)),
                            key=lambda value: len(value.root.parts))
                backup = roots[owner.root] / f"old-{index}"
                temporary_files.append(backup)
                shutil.copy2(destination, backup)
                backups[destination] = backup
        _validate(plans, staged)

        try:
            # Data first, every manifest last. Nothing is deleted before validation.
            order = [p for p in writes if p not in manifests] + manifests
            for destination in order:
                missing = []
                parent = destination.parent
                while not parent.exists():
                    missing.append(parent)
                    parent = parent.parent
                for directory in reversed(missing):
                    directory.mkdir()
                    created_dirs.append(directory)
                touched.append(destination)
                _install(staged[destination], destination)
            _before_stale_cleanup()
            for destination in sorted(stale):
                if destination.exists():
                    touched.append(destination)
                    destination.unlink()
        except BaseException:
            failures = []
            for destination in reversed(touched):
                try:
                    if destination in backups:
                        os.replace(backups[destination], destination)
                    else:
                        destination.unlink(missing_ok=True)
                except OSError as exc:
                    failures.append(exc)
            for directory in reversed(created_dirs):
                try:
                    directory.rmdir()
                except OSError:
                    pass
            if failures:
                rollback_failed = True
                raise RuntimeError("DATA_ASSET_ROLLBACK_FAILED: recovery copies in "
                                   + ", ".join(map(str, workspaces))) from failures[0]
            raise
    finally:
        if not rollback_failed:
            # Only private, freshly allocated flat staging directories are removed.
            for path in temporary_files:
                path.unlink(missing_ok=True)
            for workspace in workspaces:
                workspace.rmdir()
