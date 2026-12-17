from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values, load_dotenv


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CredentialDiagnostic:
    env_name: str
    key_source: str
    present: bool
    length: int
    prefix: str


def load_project_environment(repository_root: Path) -> set[str]:
    """Load the repository .env with priority over inherited environment values.

    The returned names identify non-empty values declared by the project file;
    callers can use them for source diagnostics without persisting any secret.
    """

    env_path = repository_root / ".env"
    declared = {
        str(name)
        for name, value in dotenv_values(env_path).items()
        if value is not None and str(value).strip()
    }
    load_dotenv(env_path, override=True)
    return declared


def credential_diagnostic(env_name: str, project_env_names: set[str]) -> CredentialDiagnostic:
    value = os.getenv(env_name) or ""
    source = "project_env" if value and env_name in project_env_names else (
        "system_env" if value else "missing"
    )
    visible = min(4, max(0, len(value) - 1))
    return CredentialDiagnostic(
        env_name=env_name,
        key_source=source,
        present=bool(value),
        length=len(value),
        prefix=(value[:visible] + "***") if visible else "",
    )


def log_credential_diagnostic(env_name: str, project_env_names: set[str]) -> None:
    diagnostic = credential_diagnostic(env_name, project_env_names)
    logger.info(
        "Credential: env=%s; key_source=%s; present=%s; length=%d; prefix=%s",
        diagnostic.env_name,
        diagnostic.key_source,
        diagnostic.present,
        diagnostic.length,
        diagnostic.prefix or "<none>",
    )
