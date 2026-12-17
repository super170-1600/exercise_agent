"""Internal result contract for validator adapters."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class ValidationIssue:
    """One existing validation code and its available context."""

    code: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_code(
        cls,
        code: str,
        *,
        message: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ValidationIssue:
        return cls(code, message if message is not None else code, details or {})


@dataclass(frozen=True)
class ValidationResult:
    """Common internal representation without changing validator outputs."""

    passed: bool
    errors: tuple[ValidationIssue, ...] = ()
    warnings: tuple[ValidationIssue, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_codes(
        cls,
        *,
        errors: Iterable[str] = (),
        warnings: Iterable[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> ValidationResult:
        error_issues = tuple(ValidationIssue.from_code(code) for code in errors)
        warning_issues = tuple(
            ValidationIssue.from_code(code) for code in warnings
        )
        return cls(
            passed=not error_issues,
            errors=error_issues,
            warnings=warning_issues,
            metadata=metadata or {},
        )

    @property
    def error_codes(self) -> tuple[str, ...]:
        return tuple(issue.code for issue in self.errors)

    @property
    def warning_codes(self) -> tuple[str, ...]:
        return tuple(issue.code for issue in self.warnings)
