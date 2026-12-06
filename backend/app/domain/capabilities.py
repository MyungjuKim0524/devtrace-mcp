"""Project capability calculation without DB persistence (P1).

Capabilities are derived deterministically from Project metadata and Source aggregates
in a single query (no N+1 queries on list endpoints).
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Project, Source
from app.domain.source_kinds import CONVERSATION_LOG_KINDS


class Capability(StrEnum):
    """Supported analysis/Q&A capabilities for a project."""

    STRUCTURE_QNA = "STRUCTURE_QNA"
    ROLE_ATTRIBUTION = "ROLE_ATTRIBUTION"
    CROSS_VALIDATED_QNA = "CROSS_VALIDATED_QNA"


def has_valid_repository(project: Project) -> bool:
    """Return True when the project points to a valid registered repository."""
    commit = (project.baseline_commit or "").strip()
    if not commit or not commit.strip("0"):
        return False
    return (project.repository_ref or "").strip() != "private://session-logs"


def compute_project_capabilities(
    project: Project,
    *,
    has_verified_log: bool,
) -> tuple[list[str], list[str]]:
    """Compute (available_capabilities, missing_inputs) from Project + log existence."""
    has_repo = has_valid_repository(project)
    available: list[str] = []
    missing: list[str] = []

    if has_repo:
        available.append(Capability.STRUCTURE_QNA.value)
    else:
        missing.append("valid_repository")

    if has_verified_log:
        available.append(Capability.ROLE_ATTRIBUTION.value)
    else:
        missing.append("verified_log")

    if has_repo and has_verified_log:
        available.append(Capability.CROSS_VALIDATED_QNA.value)

    return available, missing


def fetch_verified_log_project_ids(
    db: Session,
    project_ids: Sequence[str],
) -> set[str]:
    """Batch-fetch project IDs that have at least one non-blocked conversation log Source."""
    if not project_ids:
        return set()
    rows = db.scalars(
        select(Source.project_id)
        .where(
            Source.project_id.in_(list(project_ids)),
            Source.kind.in_(CONVERSATION_LOG_KINDS),
            Source.validation_status != "blocked",
        )
        .distinct()
    ).all()
    return set(rows)


def project_has_verified_log(db: Session, project_id: str) -> bool:
    """Return True if the project has at least one non-blocked conversation log Source."""
    return (
        db.scalar(
            select(Source.id)
            .where(
                Source.project_id == project_id,
                Source.kind.in_(CONVERSATION_LOG_KINDS),
                Source.validation_status != "blocked",
            )
            .limit(1)
        )
        is not None
    )
