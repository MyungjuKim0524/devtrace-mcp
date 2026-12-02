"""Project-scoped repository operations and Hard Delete (DB + logs/<project_id>/)."""

from __future__ import annotations

import shutil
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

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
        self._session.delete(project)
        self._session.commit()

        safe_name = Path(project_id).name
        if not safe_name or safe_name in {".", ".."}:
            return True

        for base_dir in (log_dir, repos_dir):
            if base_dir is None:
                continue
            resolved_base = base_dir.resolve()
            target_dir = (resolved_base / safe_name).resolve()
            if (
                target_dir != resolved_base
                and target_dir.is_relative_to(resolved_base)
                and target_dir.exists()
            ):
                shutil.rmtree(target_dir)
        return True
