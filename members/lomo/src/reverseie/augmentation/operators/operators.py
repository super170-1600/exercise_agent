from __future__ import annotations

from enum import Enum


class ComplexityOperator(str, Enum):
    TARGET_DISTANCE = "target_distance"
    CROSS_CLAUSE = "cross_clause"
    INFORMATION_REORDER = "information_reorder"
    NESTED_CLAUSE = "nested_clause"


OPERATOR_REGISTRY = {operator.value: operator for operator in ComplexityOperator}


def get_operator(name: str) -> ComplexityOperator:
    try:
        return OPERATOR_REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"Unknown complexity operator {name!r}") from exc
