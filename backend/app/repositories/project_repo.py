"""Project-scoped repository operations and Hard Delete (DB + logs/<project_id>/)."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.fs import remove_tree
from app.db.models import Evidence, Project, Source


class ProjectRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def get_project(self, project_id: str) -> Project | None:
        return self._session.get(Project, project_id)

    def get_source(self, project_id: str, source_id: str) -> Source | None:
        stmt = select(Source).where(Source.project_id == project_id, Source.id == source_id)
        return self._session.scalar(stmt)

    def get_evidence(self, project_id: str, evidence_id: str) -> Evidence | None:
        stmt = select(Evidence).where(
            Evidence.project_id == project_id, Evidence.id == evidence_id
        )
        return self._session.scalar(stmt)

    def delete_project(
        self, project_id: str, log_dir: Path | None = None, repos_dir: Path | None = None
    ) -> bool:
        """Hard delete project (cascading sources/evidence), trace dir, and cloned repo dir."""
        project = self.get_project(project_id)
        if project is None:
            return False

        safe_name = Path(project_id).name
        if (
            not safe_name
            or safe_name != project_id
            or safe_name in {".", ".."}
            or "/" in project_id
            or "\\" in project_id
        ):
            self._session.delete(project)
            self._session.commit()
            return True

        for base_dir in (log_dir, repos_dir):
            if base_dir is None:
                continue
            resolved_base = base_dir.resolve()
            candidate = resolved_base / safe_name
            if candidate.is_symlink() or (
                hasattr(candidate, "is_junction") and candidate.is_junction()
            ):
                continue
            target_dir = candidate.resolve()
            if (
                target_dir != resolved_base
                and target_dir.is_relative_to(resolved_base)
                and target_dir.is_dir()
            ):
                remove_tree(target_dir)
        # Delete filesystem artifacts before committing the DB deletion. If a
        # filesystem operation fails, the project row remains discoverable so
        # retention cleanup can retry instead of orphaning sensitive artifacts.
        self._session.delete(project)
        self._session.commit()
        return True
