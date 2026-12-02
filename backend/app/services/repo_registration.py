"""Safe repository registration and path/commit validation (T01-04, ADR-015 G-02)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.tools.git_runner import (
    GitRunnerError,
    clone_public_github_repo,
    run_git,
    validate_public_github_url,
)

_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40,64}$")
_ARCHIVE_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_FORBIDDEN_SCOPE_PREFIXES = (".env", "secrets/", "private/", ".git/", "raw_logs/")


class RepoRegistrationError(ValueError):
    """Raised when repository registration violates security or contract rules."""


class ValidatedRepoRegistration(BaseModel):
    source_type: Literal["local_path", "archive", "remote_url"]
    repository_ref: str
    baseline_commit: str
    allowed_scope: list[str] = Field(default_factory=list)
    cloned_repo_path: Path | None = None


def resolve_safe_repo_path(repo_root: Path, rel_path: str) -> Path:
    """Resolve a relative path inside repo_root and block traversal or symlink escapes."""
    if not rel_path or Path(rel_path).is_absolute() or ".." in Path(rel_path).parts:
        raise RepoRegistrationError("Path must be a relative path inside repository.")
    resolved_root = repo_root.resolve()
    candidate = (resolved_root / rel_path).resolve()
    if not candidate.is_relative_to(resolved_root):
        raise RepoRegistrationError("Resolved path escapes repository root.")
    return candidate


def validate_allowed_scope(scope: list[str]) -> list[str]:
    """Validate and normalize allowed_scope entries, blocking secret directories."""
    if not scope:
        raise RepoRegistrationError("allowed_scope must contain at least one path.")
    cleaned: list[str] = []
    for entry in scope:
        norm = entry.strip().replace("\\", "/")
        if not norm or norm.startswith("/") or ".." in Path(norm).parts or ":" in norm:
            raise RepoRegistrationError(f"Invalid scope entry: {entry}")
        lowered = norm.lower()
        if any(
            lowered == prefix.rstrip("/") or lowered.startswith(prefix)
            for prefix in _FORBIDDEN_SCOPE_PREFIXES
        ):
            raise RepoRegistrationError(f"Forbidden sensitive scope entry: {entry}")
        cleaned.append(norm)
    return cleaned


def resolve_local_git_commit(repo_root: Path, commit_ref: str) -> str:
    """Resolve and verify a commit ref (SHA, HEAD, branch) to full 40-char SHA."""
    try:
        out = run_git(repo_root, "rev-parse", ["--verify", f"{commit_ref}^{{commit}}"])
    except GitRunnerError as exc:
        raise RepoRegistrationError(f"Commit ref '{commit_ref}' could not be verified.") from exc
    sha = out.strip()
    if not _COMMIT_SHA_RE.match(sha):
        raise RepoRegistrationError("Resolved git commit SHA is invalid.")
    return sha


def validate_repo_registration(
    *,
    source_type: str,
    repository_ref: str,
    baseline_commit: str,
    allowed_scope: list[str],
    external_transfer_consent: bool,
    clone_target_dir: Path | None = None,
    clone_timeout_seconds: int = 60,
    max_clone_size_mb: int = 100,
    profile: Literal["local", "contest"] = "local",
) -> ValidatedRepoRegistration:
    """Validate repository registration against V1.0 G-02 & security rules."""
    if source_type not in {"local_path", "archive", "remote_url"}:
        raise RepoRegistrationError(
            "V1.0 only supports local_path, archive, or public GitHub remote_url."
        )
    if profile == "contest" and source_type != "remote_url":
        raise RepoRegistrationError(
            "Contest profile only allows public GitHub remote_url registration (Path B)."
        )
    if not external_transfer_consent:
        raise RepoRegistrationError("External transfer consent is required.")

    cleaned_scope = validate_allowed_scope(allowed_scope)

    resolved_commit = baseline_commit.strip()
    cloned_path: Path | None = None
    if source_type == "local_path":
        repo_path = Path(repository_ref).resolve()
        if not repo_path.is_dir():
            raise RepoRegistrationError("local_path repository directory does not exist.")
        resolved_commit = resolve_local_git_commit(repo_path, resolved_commit)
    elif source_type == "remote_url":
        try:
            validate_public_github_url(repository_ref)
            if clone_target_dir is not None:
                cloned_path = clone_public_github_repo(
                    repository_ref,
                    clone_target_dir,
                    timeout_seconds=clone_timeout_seconds,
                    max_size_mb=max_clone_size_mb,
                )
                resolved_commit = resolve_local_git_commit(cloned_path, resolved_commit)
            elif not _ARCHIVE_SHA_RE.match(resolved_commit):
                raise RepoRegistrationError("baseline_commit must be a valid git commit SHA.")
        except GitRunnerError as exc:
            raise RepoRegistrationError(str(exc)) from exc
    elif not _ARCHIVE_SHA_RE.match(resolved_commit):
        raise RepoRegistrationError("baseline_commit must be a valid git commit SHA.")

    return ValidatedRepoRegistration(
        source_type=source_type,  # type: ignore[arg-type]
        repository_ref=repository_ref,
        baseline_commit=resolved_commit,
        allowed_scope=cleaned_scope,
        cloned_repo_path=cloned_path,
    )
