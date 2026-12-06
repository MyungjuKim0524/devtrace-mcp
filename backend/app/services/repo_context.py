"""Repository root resolution shared by every investigation path (TC-55 (B), ADR-020).

- local_path project   -> `repository_ref` directory
- remote_url project   -> `settings.repos_dir/<project_id>` (local profile clone)
- contest private log  -> linked Path B clone (`resolve_private_project_repo_context`)

No new Git access is introduced: callers hand the root to `ToolScopeContext`, and every read
still goes through `git_tools` + `scope_guard` with the project's `allowed_scope` (C03).
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import Project
from app.services.contest_repo_b import (
    attach_completed_repo_link,
    resolve_private_project_repo_context,
)

_NULL_COMMIT = "0" * 40


def resolve_registered_repo_root(proj: Project, settings: Settings) -> Path | None:
    """Directory of a registered (local_path / cloned remote_url) repository, if present."""
    if proj.source_type == "local_path":
        candidate = Path(proj.repository_ref)
        return candidate if candidate.is_dir() else None
    cloned = settings.repos_dir / proj.id
    return cloned if cloned.is_dir() else None


def resolve_crosscheck_repo_context(
    db: Session,
    settings: Settings,
    proj: Project,
    *,
    commit: bool = True,
) -> tuple[Path | None, list[str]]:
    """(repo_root, allowed_scope) for TC-33 cross-check, or (None, []) to keep log-only judgment.

    Returns None when the baseline commit is missing/all-zero (no pinned repository state) or
    no repository directory exists.
    """
    if proj.source_type == "private_log" and (
        not proj.baseline_commit or proj.baseline_commit == _NULL_COMMIT
    ):
        # A repo link that was still cloning at creation time is attached on first use.
        attach_completed_repo_link(db, settings, proj, commit=commit)
    if not proj.baseline_commit or proj.baseline_commit == _NULL_COMMIT:
        return None, []
    if proj.source_type == "private_log":
        # Contest private projects only reach a repository through the vetted Path B clone.
        return resolve_private_project_repo_context(db, settings, proj)
    root = resolve_registered_repo_root(proj, settings)
    if root is not None:
        return root, list(proj.allowed_scope or [])
    return None, []
