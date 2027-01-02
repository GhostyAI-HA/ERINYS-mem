"""Server-owned ERINYS authorization context and policy checks."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from ._compat import StrEnum

from pydantic import BaseModel, ConfigDict, field_validator

from .config import ErinysConfig

logger = logging.getLogger(__name__)

ALL_PROJECTS = "*"


class Capability(StrEnum):
    READ = "read"
    WRITE = "write"
    DELETE = "delete"
    EXPORT = "export"
    TRAVERSE = "traverse"
    BACKFILL = "backfill"
    GLOBAL_READ = "global_read"
    GLOBAL_WRITE = "global_write"


DEFAULT_CAPABILITIES = frozenset(Capability)
READ_CAPABILITIES = frozenset({Capability.READ, Capability.EXPORT, Capability.TRAVERSE})


class RequestContext(BaseModel):
    """Authenticated authority supplied by the host, never by a tool caller."""

    model_config = ConfigDict(frozen=True)

    authenticated_principal: str
    allowed_projects: frozenset[str]
    allowed_scopes: frozenset[str]
    capabilities: frozenset[Capability]

    @field_validator("authenticated_principal")
    @classmethod
    def _principal_is_present(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("authenticated_principal must not be empty")
        return value

    @classmethod
    def from_config(cls, config: ErinysConfig) -> RequestContext:
        capabilities = _capabilities(config.access_capabilities)
        return cls(
            authenticated_principal=config.authenticated_principal,
            allowed_projects=frozenset(config.allowed_projects),
            allowed_scopes=frozenset(config.allowed_scopes),
            capabilities=capabilities,
        )


class AccessDeniedError(PermissionError):
    """Stable fail-closed authorization error."""


def _capabilities(values: tuple[str, ...]) -> frozenset[Capability]:
    if not values:
        # Set but empty ("", ",", spaces) grants nothing. Unset falls back to "*" in ErinysConfig.
        logger.warning(
            "ERINYS_CAPABILITIES is set but empty: no capability is granted "
            "(unset it to use the default '*')",
        )
        return frozenset()
    if ALL_PROJECTS in values:
        return DEFAULT_CAPABILITIES
    return frozenset(Capability(value) for value in values)


def _requires_global(scope: str, project: str | None) -> bool:
    return scope == "global" or project is None


def authorize_project(
    context: RequestContext,
    project: str | None,
    scope: str,
    capability: Capability,
) -> None:
    _authorize_capability(context, capability)
    _authorize_scope(context, scope)
    _authorize_project_name(context, project, scope)
    _authorize_global(context, project, scope, capability)


def authorize_record(
    context: RequestContext,
    record: Mapping[str, object],
    capability: Capability,
) -> None:
    project = record.get("project")
    project_name = _optional_text(project)
    scope = str(record.get("scope") or ("project" if project_name else "global"))
    authorize_project(context, project_name, scope, capability)


def authorize_query(
    context: RequestContext,
    project: str | None,
    capability: Capability,
) -> None:
    if project is None and ALL_PROJECTS not in context.allowed_projects:
        raise AccessDeniedError("explicit project is required by server policy")
    authorize_project(context, project, "project" if project else "global", capability)


def record_allowed(context: RequestContext, record: Mapping[str, object]) -> bool:
    try:
        authorize_record(context, record, Capability.READ)
    except AccessDeniedError:
        return False
    return True


def _authorize_capability(context: RequestContext, capability: Capability) -> None:
    if capability not in context.capabilities:
        raise AccessDeniedError(f"capability denied: {capability.value}")


def _authorize_scope(context: RequestContext, scope: str) -> None:
    if scope not in context.allowed_scopes:
        raise AccessDeniedError(f"scope denied: {scope}")


def _authorize_project_name(
    context: RequestContext,
    project: str | None,
    scope: str,
) -> None:
    if scope == "project" and project is None:
        raise AccessDeniedError("project scope requires a project")
    if project and not _project_allowed(context, project):
        raise AccessDeniedError(f"project denied: {project}")


def _project_allowed(context: RequestContext, project: str) -> bool:
    return ALL_PROJECTS in context.allowed_projects or project in context.allowed_projects


def _authorize_global(
    context: RequestContext,
    project: str | None,
    scope: str,
    capability: Capability,
) -> None:
    if not _requires_global(scope, project):
        return
    required = Capability.GLOBAL_READ if capability in READ_CAPABILITIES else Capability.GLOBAL_WRITE
    _authorize_capability(context, required)


def _optional_text(value: object) -> str | None:
    return None if value is None else str(value)
