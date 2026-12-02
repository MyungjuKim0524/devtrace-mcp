"""Path B async public GitHub registration and deterministic Git-only analysis (TC-04)."""

from __future__ import annotations

import re
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.db.models import (
    Claim,
    ClaimEvidence,
    DevelopmentEvent,
    Evidence,
    Project,
    RegistrationJob,
    Source,
)
from app.security.masking import mask_sensitive_text
from app.tools.contest_mcp_common import cap_tool_response
from app.tools.git_runner import (
    GitRunnerError,
    clone_public_github_repo,
    run_git,
    validate_public_github_url,
)
from app.tools.scope_guard import is_sensitive_path

_AI_COAUTHOR_RE = re.compile(
    r"(?:co-authored-by\s*:.*?(?:claude|copilot|gemini|chatgpt|cursor|anthropic|openai|aider|devin)"
    r"|generated\s+with\s+(?:claude|copilot|gemini|chatgpt|cursor|ai)"
    r"|ai-assisted)",
    re.IGNORECASE,
)
_DOC_NAME_RE = re.compile(
    r"(?:^|/)(?:readme[^/]*|architecture[^/]*|design[^/]*|.*adr[^/]*\.md|docs/.+\.md)$",
    re.IGNORECASE,
)

# Single-worker executor + lock guarantees at most 1 concurrent background clone/analysis job.
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="path-b")
_JOB_LOCK = threading.Lock()


def _mask(text: str) -> str:
    return mask_sensitive_text(text)


def _derive_allowed_scope(files: list[str]) -> list[str]:
    top_entries: list[str] = []
    seen: set[str] = set()
    for rel in files:
        if is_sensitive_path(rel):
            continue
        top = rel.split("/", 1)[0]
        if top and top not in seen:
            seen.add(top)
            top_entries.append(top)
    return top_entries[:50] or ["README.md"]


def _analyze_cloned_repo(
    repo_dir: Path,
    baseline_commit: str,
) -> dict[str, Any]:
    """Run deterministic Git-only analysis (timeline, changed files, AI signals, docs)."""
    raw_log = run_git(
        repo_dir,
        "log",
        ["-n", "50", "--format=%H%x1f%aI%x1f%s%x1f%b%x1e"],
    )
    commit_timeline: list[dict[str, str]] = []
    ai_tool_signal_commits: list[dict[str, str]] = []

    for record in raw_log.split("\x1e"):
        rec = record.strip()
        if not rec:
            continue
        parts = rec.split("\x1f", 3)
        if len(parts) < 3:
            continue
        commit_hash = parts[0].strip()
        committed_at = parts[1].strip()
        subject = _mask(parts[2].strip())[:200]
        body = parts[3] if len(parts) > 3 else ""
        commit_timeline.append(
            {
                "commit_hash": commit_hash[:12],
                "committed_at": committed_at,
                "subject": subject,
            }
        )
        match = _AI_COAUTHOR_RE.search(f"{parts[2]}\n{body}")
        if match is not None:
            ai_tool_signal_commits.append(
                {
                    "commit_hash": commit_hash[:12],
                    "signal": "AI 도구 관여 커밋",
                    "marker": _mask(match.group(0))[:120],
                }
            )

    raw_changed = run_git(repo_dir, "log", ["-n", "20", "--name-only", "--pretty=format:"])
    changed_files = sorted(
        {
            line.strip()
            for line in raw_changed.splitlines()
            if line.strip() and not is_sensitive_path(line.strip())
        }
    )[:100]

    raw_tree = run_git(repo_dir, "ls-tree", ["-r", "--name-only", baseline_commit])
    all_files = [
        line.strip()
        for line in raw_tree.splitlines()
        if line.strip() and not is_sensitive_path(line.strip())
    ]
    docs = sorted(f for f in all_files if _DOC_NAME_RE.search(f))[:50]

    return {
        "actor_attribution": "UNDETERMINED",
        "actor_attribution_reason": (
            "경로 B 공개 저장소 분석은 대화 로그 없이 Git 이력·구조·문서만 사용합니다."
        ),
        "baseline_commit": baseline_commit,
        "commit_timeline": commit_timeline[:30],
        "changed_files": changed_files[:50],
        "ai_tool_signal_commits": ai_tool_signal_commits[:30],
        "ai_tool_signal_count": len(ai_tool_signal_commits),
        "docs": docs,
        "allowed_scope": _derive_allowed_scope(all_files),
    }


def _mark_job_rejected_or_failed(
    session_factory: sessionmaker[Session],
    job_id: str,
    *,
    status: str,
    error_code: str,
    error_message: str,
) -> None:
    with session_factory() as db:
        job = db.get(RegistrationJob, job_id)
        if job is None:
            return
        job.status = status
        job.error_code = error_code
        job.error_message = _mask(error_message)[:500]
        job.updated_at = datetime.now(UTC)
        db.commit()


def process_registration_job(
    session_factory: sessionmaker[Session],
    settings: Settings,
    *,
    job_id: str,
    repository_url: str,
    project_name: str,
) -> None:
    """Execute clone, limit checks, deterministic Git-only analysis, and DB persistence."""
    with _JOB_LOCK:
        with session_factory() as db:
            job = db.get(RegistrationJob, job_id)
            if job is None:
                return
            job.status = "RUNNING"
            job.updated_at = datetime.now(UTC)
            db.commit()

        project_id = f"pub-{uuid.uuid4().hex[:12]}"
        target_dir = settings.repos_dir / project_id

        try:
            clone_public_github_repo(
                repository_url,
                target_dir,
                timeout_seconds=settings.path_b_timeout_seconds,
                max_size_mb=settings.path_b_max_size_mb,
            )
        except GitRunnerError as exc:
            msg = str(exc)
            is_limit = "limit" in msg.lower() or "timed out" in msg.lower()
            _mark_job_rejected_or_failed(
                session_factory,
                job_id,
                status="REJECTED" if is_limit else "FAILED",
                error_code="REPO_LIMIT_EXCEEDED" if is_limit else "CLONE_FAILED",
                error_message=msg,
            )
            return

        try:
            commit_count_raw = run_git(target_dir, "rev-list", ["--count", "HEAD"]).strip()
            commit_count = int(commit_count_raw)
            if commit_count > settings.path_b_max_commits:
                shutil.rmtree(target_dir, ignore_errors=True)
                _mark_job_rejected_or_failed(
                    session_factory,
                    job_id,
                    status="REJECTED",
                    error_code="COMMIT_LIMIT_EXCEEDED",
                    error_message=(
                        f"저장소 커밋 수({commit_count}개)가 "
                        f"상한({settings.path_b_max_commits}개)을 초과했습니다."
                    ),
                )
                return

            baseline_commit = run_git(target_dir, "rev-parse", ["HEAD"]).strip()
            analysis = _analyze_cloned_repo(target_dir, baseline_commit)
        except (GitRunnerError, ValueError) as exc:
            shutil.rmtree(target_dir, ignore_errors=True)
            _mark_job_rejected_or_failed(
                session_factory,
                job_id,
                status="FAILED",
                error_code="ANALYSIS_FAILED",
                error_message=str(exc),
            )
            return

        with session_factory() as db:
            proj = Project(
                id=project_id,
                name=_mask(project_name)[:120],
                source_type="remote_url",
                repository_ref=repository_url,
                baseline_commit=baseline_commit,
                allowed_scope=analysis["allowed_scope"],
                consent_scope="public_github_git_only",
            )
            db.add(proj)
            db.flush()

            src = Source(
                id=f"src-{uuid.uuid4().hex[:12]}",
                project_id=project_id,
                kind="git_commit",
                external_id=repository_url,
                version=baseline_commit,
            )
            db.add(src)
            db.flush()

            ev_ids: list[str] = []
            for idx, item in enumerate(analysis["commit_timeline"][:10]):
                eid = f"ev-{uuid.uuid4().hex[:12]}"
                ev_ids.append(eid)
                db.add(
                    Evidence(
                        id=eid,
                        project_id=project_id,
                        source_id=src.id,
                        locator=f"git:{item['commit_hash']}",
                        safe_excerpt=f"{item['committed_at']} {item['subject']}",
                        content_hash=f"{baseline_commit[:12]}-{idx}",
                    )
                )
            db.flush()

            db.add(
                DevelopmentEvent(
                    id=f"de-{uuid.uuid4().hex[:12]}",
                    project_id=project_id,
                    actor="UNDETERMINED",
                    action="git_history_observed",
                    summary=_mask(
                        f"공개 저장소 Git 이력 관측 ({len(analysis['commit_timeline'])}건 커밋, "
                        f"AI 도구 관여 커밋 신호 {analysis['ai_tool_signal_count']}건)"
                    ),
                )
            )
            claim = Claim(
                id=f"clm-{uuid.uuid4().hex[:12]}",
                project_id=project_id,
                statement="공개 저장소 Git 이력 기반 구조 및 문서가 관측되었습니다.",
                verification_status="DIRECT_OBSERVED" if ev_ids else "UNDETERMINED",
                uncertainty_reason=(
                    None if ev_ids else "관측된 커밋 근거가 없습니다."
                ),
            )
            db.add(claim)
            db.flush()
            if ev_ids:
                db.add(
                    ClaimEvidence(
                        project_id=project_id,
                        claim_id=claim.id,
                        evidence_id=ev_ids[0],
                    )
                )

            db.add(
                Claim(
                    id=f"clm-{uuid.uuid4().hex[:12]}",
                    project_id=project_id,
                    statement=(
                        "커밋 작성자 및 인간/AI 행동 귀속은 대화 로그 부재로 판단 유보입니다."
                    ),
                    verification_status="UNDETERMINED",
                    uncertainty_reason=analysis["actor_attribution_reason"],
                )
            )

            job = db.get(RegistrationJob, job_id)
            if job is not None:
                job.status = "COMPLETED"
                job.project_id = project_id
                job.summary = {
                    k: v
                    for k, v in analysis.items()
                    if k != "allowed_scope"
                }
                job.updated_at = datetime.now(UTC)
            db.commit()


def register_public_repo_service(
    session_factory: sessionmaker[Session],
    settings: Settings,
    *,
    repository_url: str,
    project_name: str | None = None,
    run_async: bool = True,
) -> dict[str, Any]:
    """Validate public GitHub URL & daily limit, persist job, and enqueue background analysis."""
    try:
        clean_url = validate_public_github_url(repository_url)
    except GitRunnerError as exc:
        return cap_tool_response(
            {
                "accepted": False,
                "status": "REJECTED",
                "error": "INVALID_PUBLIC_GITHUB_URL",
                "reason": str(exc),
            },
            max_chars=settings.mcp_max_response_chars,
        )

    today_start = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    with session_factory() as db:
        daily_count = db.scalar(
            select(func.count())
            .select_from(RegistrationJob)
            .where(
                RegistrationJob.created_at >= today_start,
                RegistrationJob.status != "REJECTED",
            )
        ) or 0
        if daily_count >= settings.path_b_daily_limit:
            return cap_tool_response(
                {
                    "accepted": False,
                    "status": "REJECTED",
                    "error": "DAILY_LIMIT_EXCEEDED",
                    "reason": (
                        f"일일 공개 저장소 등록 상한({settings.path_b_daily_limit}건)을 "
                        "초과했습니다."
                    ),
                },
                max_chars=settings.mcp_max_response_chars,
            )

        job_id = f"job-{uuid.uuid4().hex[:12]}"
        derived_name = (
            project_name.strip()
            if project_name and project_name.strip()
            else clean_url.rstrip("/").split("/")[-1]
        )
        db.add(
            RegistrationJob(
                id=job_id,
                repository_url=clean_url,
                status="PENDING",
            )
        )
        db.commit()

    if run_async:
        _EXECUTOR.submit(
            process_registration_job,
            session_factory,
            settings,
            job_id=job_id,
            repository_url=clean_url,
            project_name=derived_name,
        )
    else:
        process_registration_job(
            session_factory,
            settings,
            job_id=job_id,
            repository_url=clean_url,
            project_name=derived_name,
        )

    return cap_tool_response(
        {
            "accepted": True,
            "job_id": job_id,
            "status": "PENDING" if run_async else "COMPLETED",
            "repository_url": clean_url,
        },
        max_chars=settings.mcp_max_response_chars,
    )


def get_registration_status_service(
    db: Session,
    settings: Settings,
    *,
    job_id: str,
) -> dict[str, Any]:
    """Return DB-persisted status and Git-only summary for a Path B registration job."""
    job = db.get(RegistrationJob, job_id)
    if job is None:
        return {"error": "JOB_NOT_FOUND", "message": "해당 등록 작업을 찾을 수 없습니다."}

    payload: dict[str, Any] = {
        "job_id": job.id,
        "status": job.status,
        "repository_url": job.repository_url,
        "project_id": job.project_id,
        "error_code": job.error_code,
        "error_message": job.error_message,
        "summary": job.summary,
        "created_at": job.created_at.isoformat(),
        "updated_at": job.updated_at.isoformat(),
    }
    return cap_tool_response(payload, max_chars=settings.mcp_max_response_chars)
