from __future__ import annotations

from .base import BaseTaskAdapter

TASK_REGISTRY: dict[str, type[BaseTaskAdapter]] = {}


def register_task(name: str, adapter: type[BaseTaskAdapter]) -> None:
    if not name or not issubclass(adapter, BaseTaskAdapter):
        raise TypeError("A task name and BaseTaskAdapter subclass are required")
    TASK_REGISTRY[name] = adapter


def get_task(name: str) -> type[BaseTaskAdapter]:
    try:
        return TASK_REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"Unknown task {name!r}; registered: {sorted(TASK_REGISTRY)}") from exc
