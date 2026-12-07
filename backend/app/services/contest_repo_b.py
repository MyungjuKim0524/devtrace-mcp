"""Path B async public GitHub registration and deterministic Git-only analysis (TC-04)."""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.fs import remove_tree
from app.db.models import (
    Claim,
    ClaimEvidence,
    DevelopmentEvent,
    Evidence,
    Project,
    RegistrationJob,
    Source,
)
from app.domain.capabilities import compute_project_capabilities, project_has_verified_log
from app.domain.source_kinds import (
    SOURCE_KIND_GIT_COMMIT,
    SOURCE_KIND_REPO_DOCUMENT,
    SOURCE_KIND_REPO_INSTRUCTION,
)
from app.security.masking import mask_sensitive_text
from app.services.tech_stack import classify_area_name
from app.tools.contest_mcp_common import cap_tool_response
from app.tools.git_runner import (
    GitRunnerError,
    clone_public_github_repo,
    run_git,
    validate_public_github_url,
)
from app.tools.scope_guard import is_sensitive_path

# 3 (2026-12-07): total commit count and analysis scope added; a stored v2 summary reported
# the 30-item timeline length as the commit count, so it must not be reused.
ANALYSIS_VERSION = 3

_AI_COAUTHOR_RE = re.compile(
    r"(?:co-authored-by\s*:.*?(?:claude|copilot|gemini|chatgpt|cursor|anthropic|openai|aider|devin)"
    r"|generated\s+with\s+(?:claude|copilot|gemini|chatgpt|cursor|ai)"
    r"|ai-assisted)",
    re.IGNORECASE,
)
_DOC_NAME_RE = re.compile(
    r"(?:^|/)(?:readme[^/]*|architecture[^/]*|design[^/]*|changelog[^/]*|.*adr[^/]*\.md|docs/.+\.md)$",
    re.IGNORECASE,
)
_INSTRUCTION_FILENAMES = frozenset(
    {"agents.md", "claude.md", ".cursorrules", ".windsurfrules", ".clinerules"}
)
_INSTRUCTION_RELPATHS = frozenset({".github/copilot-instructions.md"})

# Single-worker executor + lock guarantees at most 1 concurrent background clone/analysis job.
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="path-b")
_JOB_LOCK = threading.Lock()
_logger = logging.getLogger(__name__)
_REGISTER_LOCK = threading.Lock()
_PATH_B_DIR_RE = re.compile(r"^pub-[0-9a-f]{12}$")
_NULL_COMMIT = "0" * 40


def _is_safe_path_b_clone_dir(repos_dir_resolved: Path, candidate: Path) -> bool:
    """Return True iff candidate is a direct, non-symlink pub-<12hex> dir inside repos_dir."""
    if not _PATH_B_DIR_RE.fullmatch(candidate.name):
        return False
    if candidate.is_symlink() or candidate.is_junction():
        return False
    if candidate.parent.resolve() != repos_dir_resolved:
        return False
    return candidate.is_dir()


def _prune_path_b_clones(
    session_factory: sessionmaker[Session],
    settings: Settings,
) -> int:
    """Prune old Path B clone folders beyond retention limit and orphaned pub-* dirs.

    Never deletes DB rows, symlinks, non-pub-* folders, or paths outside repos_dir.
    Swallows OSError so pruning never breaks a completed registration.
    """
    repos_dir = settings.repos_dir
    if not repos_dir.exists() or repos_dir.is_symlink() or not repos_dir.is_dir():
        return 0
    repos_dir_resolved = repos_dir.resolve()
    deleted = 0
    errors = 0

    try:
        with session_factory() as db:
            path_b_projects = db.scalars(
                select(Project)
                .where(
                    Project.source_type == "remote_url",
                    Project.consent_scope == "public_github_git_only",
                )
                .order_by(Project.created_at.desc(), Project.id.desc())
            ).all()
            known_ids = set(db.scalars(select(Project.id)).all())

        retained_seen = 0
        for proj in path_b_projects:
            if not _PATH_B_DIR_RE.fullmatch(proj.id):
                continue
            candidate = repos_dir_resolved / proj.id
            if not _is_safe_path_b_clone_dir(repos_dir_resolved, candidate):
                continue
            retained_seen += 1
            if retained_seen > settings.path_b_max_retained_clones:
                try:
                    remove_tree(candidate)
                    deleted += 1
                except OSError:
                    errors += 1

        for entry in repos_dir_resolved.iterdir():
            if entry.name in known_ids:
                continue
            if not _is_safe_path_b_clone_dir(repos_dir_resolved, entry):
                continue
            try:
                remove_tree(entry)
                deleted += 1
            except OSError:
                errors += 1
    except OSError:
        errors += 1

    if deleted or errors:
        _logger.info(
            "Path B clone pruning finished: deleted=%d errors=%d",
            deleted,
            errors,
        )
    return deleted


def _inflight_stale_seconds(settings: Settings) -> int:
    """Upper bound for a PENDING/RUNNING job: queue of daily-limit jobs, each <= timeout x 2."""
    return max(900, settings.path_b_timeout_seconds * 2 * (settings.path_b_daily_limit + 1))


def _normalize_github_repo_key(url: str) -> str | None:
    """Extract canonical lowercase 'owner/repo' from a GitHub URL, or None if malformed."""
    cleaned = url.strip().rstrip("/")
    if cleaned.lower().endswith(".git"):
        cleaned = cleaned[:-4].rstrip("/")
    prefix = "https://github.com/"
    if not cleaned.lower().startswith(prefix):
        return None
    rest = cleaned[len(prefix) :]
    parts = [p for p in rest.split("/") if p]
    if len(parts) != 2:
        return None
    return f"{parts[0]}/{parts[1]}".lower()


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


def _is_instruction_file(rel_path: str) -> bool:
    lowered = rel_path.strip().lower()
    if lowered in _INSTRUCTION_RELPATHS:
        return True
    return PurePosixPath(lowered).name in _INSTRUCTION_FILENAMES


def _is_in_allowed_scope(rel_path: str, allowed_scope: list[str]) -> bool:
    if not allowed_scope:
        return False
    top = rel_path.split("/", 1)[0]
    return rel_path in allowed_scope or top in allowed_scope


def _collect_repo_doc_evidences(
    repo_dir: Path,
    baseline_commit: str,
    allowed_scope: list[str],
    *,
    max_files: int = 20,
    max_bytes: int = 65536,
    excerpt_max_chars: int = 400,
) -> list[dict[str, str]]:
    """Read repo docs and AI instruction files at baseline_commit via git show (TC-25)."""
    try:
        raw_tree = run_git(repo_dir, "ls-tree", ["-r", baseline_commit])
    except GitRunnerError:
        return []

    candidates: list[str] = []
    for line in raw_tree.splitlines():
        if "\t" not in line:
            continue
        meta, rel = line.split("\t", 1)
        rel = rel.strip()
        mode = meta.split(" ", 1)[0].strip()
        if mode == "120000":  # exclude symlinks
            continue
        if not rel or is_sensitive_path(rel) or not _is_in_allowed_scope(rel, allowed_scope):
            continue
        if _is_instruction_file(rel) or _DOC_NAME_RE.search(rel):
            candidates.append(rel)

    selected = sorted(dict.fromkeys(candidates))[:max_files]
    collected: list[dict[str, str]] = []
    for rel in selected:
        try:
            size_raw = run_git(repo_dir, "cat-file", ["-s", f"{baseline_commit}:{rel}"]).strip()
            size_bytes = int(size_raw)
        except (GitRunnerError, ValueError):
            continue
        if size_bytes <= 0 or size_bytes > max_bytes * 8:
            continue
        try:
            raw_content = run_git(repo_dir, "show", [f"{baseline_commit}:{rel}"])
        except GitRunnerError:
            continue
        if "\x00" in raw_content:
            continue
        bounded = raw_content[:max_bytes]
        # The locator must describe only the lines actually stored, otherwise verify_claim
        # would accept this evidence for content that was never kept (C04). Keep whole
        # masked lines up to the excerpt limit (the first line may be cut).
        kept_lines: list[str] = []
        used = 0
        for raw_line in bounded.splitlines():
            masked_line = _mask(raw_line)
            add = len(masked_line) + (1 if kept_lines else 0)
            if used + add > excerpt_max_chars:
                if not kept_lines:
                    kept_lines.append(masked_line[:excerpt_max_chars])
                break
            kept_lines.append(masked_line)
            used += add
        end_line = max(1, len(kept_lines))
        # Second pass over the joined excerpt catches patterns spanning several lines.
        safe_excerpt = _mask("\n".join(kept_lines))[:excerpt_max_chars].strip()
        if not safe_excerpt:
            continue
        is_instr = _is_instruction_file(rel)
        prefix = "instr" if is_instr else "doc"
        collected.append(
            {
                "source_kind": (
                    SOURCE_KIND_REPO_INSTRUCTION if is_instr else SOURCE_KIND_REPO_DOCUMENT
                ),
                "locator": f"{prefix}:{_mask(rel)}:L1-L{end_line}@{baseline_commit[:7]}",
                "safe_excerpt": safe_excerpt,
                "content_hash": hashlib.sha256(safe_excerpt.encode("utf-8")).hexdigest(),
            }
        )
    return collected


def _analyze_cloned_repo(
    repo_dir: Path,
    baseline_commit: str,
    *,
    max_doc_files: int = 20,
    max_doc_bytes: int = 65536,
    doc_excerpt_max_chars: int = 400,
    total_commit_count: int | None = None,
) -> dict[str, Any]:
    """Run deterministic Git-only analysis (timeline, areas, AI signals, docs)."""
    raw_log = run_git(
        repo_dir,
        "log",
        ["-n", "50", "--format=%H%x1f%aI%x1f%s%x1f%b%x1e"],
    )
    raw_commit_files = run_git(
        repo_dir,
        "log",
        ["-n", "30", "--name-only", "--format=__COMMIT__:%H"],
    )
    files_by_commit: dict[str, list[str]] = {}
    current_hash: str | None = None
    for line in raw_commit_files.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("__COMMIT__:"):
            current_hash = stripped.split(":", 1)[1].strip()
            files_by_commit.setdefault(current_hash, [])
        elif current_hash is not None:
            files_by_commit[current_hash].append(stripped)

    commit_timeline: list[dict[str, str]] = []
    ai_tool_signal_commits: list[dict[str, str]] = []
    commit_details: list[dict[str, Any]] = []
    area_counts: dict[str, int] = {}
    area_ai_counts: dict[str, int] = {}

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
        has_ai_signal = match is not None
        if match is not None:
            ai_tool_signal_commits.append(
                {
                    "commit_hash": commit_hash[:12],
                    "signal": "AI 도구 관여 커밋",
                    "marker": _mask(match.group(0))[:120],
                }
            )

        areas_for_commit: list[str] = []
        seen_areas: set[str] = set()
        for fpath in files_by_commit.get(commit_hash, []):
            if not fpath or is_sensitive_path(fpath):
                continue
            top = fpath.split("/", 1)[0] if "/" in fpath else "root"
            area = classify_area_name(top)
            if area not in seen_areas:
                seen_areas.add(area)
                areas_for_commit.append(area)
        areas_capped = sorted(areas_for_commit)[:5]
        for area in areas_capped:
            area_counts[area] = area_counts.get(area, 0) + 1
            if has_ai_signal:
                area_ai_counts[area] = area_ai_counts.get(area, 0) + 1

        if len(commit_details) < 30:
            commit_details.append(
                {
                    "commit_hash": commit_hash[:12],
                    "committed_at": committed_at,
                    "ai_tool_signal": has_ai_signal,
                    "areas": areas_capped,
                }
            )

    area_summary = [
        {
            "area": area,
            "commit_count": area_counts[area],
            "ai_tool_signal_commit_count": area_ai_counts.get(area, 0),
        }
        for area in sorted(area_counts)
    ]

    raw_changed = run_git(repo_dir, "log", ["-n", "20", "--name-only", "--pretty=format:"])
    # Paths are returned to the builder: mask them like every other output field.
    changed_files = sorted(
        {
            _mask(line.strip())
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
    all_docs = sorted(
        _mask(f) for f in all_files if _DOC_NAME_RE.search(f) or _is_instruction_file(f)
    )
    docs = all_docs[:50]
    allowed_scope = _derive_allowed_scope(all_files)
    doc_evidences = _collect_repo_doc_evidences(
        repo_dir,
        baseline_commit,
        allowed_scope,
        max_files=max_doc_files,
        max_bytes=max_doc_bytes,
        excerpt_max_chars=doc_excerpt_max_chars,
    )

    return {
        "analysis_version": ANALYSIS_VERSION,
        "actor_attribution": "UNDETERMINED",
        "actor_attribution_reason": (
            "경로 B 공개 저장소 분석은 대화 로그 없이 Git 이력·구조·문서만 사용합니다."
        ),
        "signal_notice": (
            "AI 도구 신호는 커밋 메시지 표기일 뿐 실제 작성 주체나 기여를 뜻하지 않습니다(C01)."
        ),
        "baseline_commit": baseline_commit,
        "commit_timeline": commit_timeline[:30],
        "commit_details": commit_details,
        "area_summary": area_summary,
        "changed_files": changed_files[:50],
        "ai_tool_signal_commits": ai_tool_signal_commits[:30],
        "ai_tool_signal_count": len(ai_tool_signal_commits),
        # Each count below covers a different window of recent commits; say so, or the
        # list lengths read as totals (2026-12-07: "30 commits, 45 AI signals").
        "total_commit_count": total_commit_count,
        "analysis_scope": {
            "commits_scanned_for_ai_signals": len(commit_timeline),
            "commits_in_area_summary": len(files_by_commit),
            "commits_in_changed_files": min(20, len(commit_timeline)),
            "docs_total": len(all_docs),
            "notice": (
                "total_commit_count가 저장소 전체 커밋 수다. ai_tool_signal_count는 최근 "
                "commits_scanned_for_ai_signals개, area_summary는 최근 "
                "commits_in_area_summary개, changed_files는 최근 commits_in_changed_files개 "
                "커밋만 센 값이다. commit_timeline·commit_details·docs 목록은 길이 상한이 "
                "있으므로 목록 길이를 전체 개수로 쓰지 않는다."
            ),
        },
        "docs": docs,
        "doc_evidence_count": len(doc_evidences),
        "allowed_scope": allowed_scope,
        "_doc_evidences": doc_evidences,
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
    """Run a registration job; any unexpected error marks it FAILED (never stuck RUNNING).

    Since TC-13 reuses in-flight jobs for the same repository, a job left RUNNING by an
    unhandled exception would block that repository until restart. The exception text is
    not stored or returned (it may contain internal paths).
    """
    try:
        _run_registration_job(
            session_factory,
            settings,
            job_id=job_id,
            repository_url=repository_url,
            project_name=project_name,
        )
    except Exception as exc:  # noqa: BLE001 - last-resort guard for a background worker
        # Class name only: tracebacks/messages can carry SQL bound parameters (user-supplied
        # names, URLs) or server paths into hosting logs.
        _logger.warning(
            "Path B registration job failed unexpectedly (%s): job_id=%s",
            type(exc).__name__,
            job_id,
        )
        _mark_job_rejected_or_failed(
            session_factory,
            job_id,
            status="FAILED",
            error_code="INTERNAL_ERROR",
            error_message="등록 처리 중 예기치 않은 오류가 발생했습니다. 다시 등록해 주세요.",
        )


def _run_registration_job(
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
                remove_tree(target_dir, ignore_errors=True)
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
            analysis = _analyze_cloned_repo(
                target_dir,
                baseline_commit,
                max_doc_files=settings.repo_doc_max_files,
                max_doc_bytes=settings.repo_doc_max_bytes,
                doc_excerpt_max_chars=settings.repo_doc_excerpt_max_chars,
                total_commit_count=commit_count,
            )
        except (GitRunnerError, ValueError) as exc:
            remove_tree(target_dir, ignore_errors=True)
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
                visibility="public_repo",
            )
            db.add(proj)
            db.flush()

            seq_num = 0
            doc_evidences = analysis.pop("_doc_evidences", [])
            src_by_kind: dict[str, Source] = {}
            for doc_ev in doc_evidences:
                kind = doc_ev["source_kind"]
                doc_src = src_by_kind.get(kind)
                if doc_src is None:
                    doc_src = Source(
                        id=f"src-{uuid.uuid4().hex[:12]}",
                        project_id=project_id,
                        kind=kind,
                        external_id=f"{repository_url}#{kind}",
                        version=baseline_commit,
                    )
                    db.add(doc_src)
                    db.flush()
                    src_by_kind[kind] = doc_src
                seq_num += 1
                db.add(
                    Evidence(
                        id=f"ev-{uuid.uuid4().hex[:12]}",
                        project_id=project_id,
                        source_id=doc_src.id,
                        locator=doc_ev["locator"],
                        safe_excerpt=doc_ev["safe_excerpt"],
                        content_hash=doc_ev["content_hash"],
                        seq=seq_num,
                    )
                )
            db.flush()

            src = Source(
                id=f"src-{uuid.uuid4().hex[:12]}",
                project_id=project_id,
                kind=SOURCE_KIND_GIT_COMMIT,
                external_id=repository_url,
                version=baseline_commit,
            )
            db.add(src)
            db.flush()

            ev_ids: list[str] = []
            for idx, item in enumerate(analysis["commit_timeline"][:10]):
                eid = f"ev-{uuid.uuid4().hex[:12]}"
                ev_ids.append(eid)
                seq_num += 1
                db.add(
                    Evidence(
                        id=eid,
                        project_id=project_id,
                        source_id=src.id,
                        locator=f"git:{item['commit_hash']}",
                        safe_excerpt=f"{item['committed_at']} {item['subject']}",
                        content_hash=f"{baseline_commit[:12]}-{idx}",
                        seq=seq_num,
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
                        f"공개 저장소 Git 이력 관측 (전체 커밋 {commit_count}건, "
                        f"최근 {analysis['analysis_scope']['commits_scanned_for_ai_signals']}건 중 "
                        f"AI 도구 관여 커밋 신호 {analysis['ai_tool_signal_count']}건)"
                    ),
                )
            )
            claim = Claim(
                id=f"clm-{uuid.uuid4().hex[:12]}",
                project_id=project_id,
                statement="공개 저장소 Git 이력 기반 구조 및 문서가 관측되었습니다.",
                verification_status="DIRECT_OBSERVED" if ev_ids else "UNDETERMINED",
                claim_kind="summary",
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
                    claim_kind="summary",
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

        # Pruning must never change the result of an already COMPLETED registration:
        # any error here (DB lock, unexpected filesystem state) is logged and ignored,
        # otherwise the outer guard would flip this job to FAILED.
        try:
            _prune_path_b_clones(session_factory, settings)
        except Exception:  # noqa: BLE001 - housekeeping must not affect the job result
            _logger.warning("Path B clone pruning skipped after an unexpected error.")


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

    repo_key = _normalize_github_repo_key(clean_url)
    now = datetime.now(UTC)
    reuse_cutoff = now - timedelta(hours=settings.path_b_reuse_hours)
    # A queued/running job older than this is considered stuck (single worker, per-job
    # timeout); it is not reused so the repository can be registered again.
    stale_cutoff = now - timedelta(seconds=_inflight_stale_seconds(settings))
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

    with _REGISTER_LOCK:
        with session_factory() as db:
            if repo_key is not None:
                candidates = db.scalars(
                    select(RegistrationJob)
                    .where(RegistrationJob.status.in_(("PENDING", "RUNNING", "COMPLETED")))
                    .order_by(
                        RegistrationJob.updated_at.desc(),
                        RegistrationJob.created_at.desc(),
                    )
                ).all()
                for candidate in candidates:
                    if _normalize_github_repo_key(candidate.repository_url) != repo_key:
                        continue
                    if candidate.status in ("PENDING", "RUNNING"):
                        last_seen = candidate.updated_at or candidate.created_at
                        if last_seen.tzinfo is None:
                            last_seen = last_seen.replace(tzinfo=UTC)
                        if last_seen < stale_cutoff:
                            candidate.status = "FAILED"
                            candidate.error_code = "STALE_JOB"
                            candidate.error_message = (
                                "작업이 제한 시간 안에 끝나지 않아 종료 처리했습니다. "
                                "다시 등록해 주세요."
                            )
                            candidate.updated_at = now
                            db.commit()
                            continue
                        return cap_tool_response(
                            {
                                "accepted": True,
                                "job_id": candidate.id,
                                "status": candidate.status,
                                "repository_url": candidate.repository_url,
                                "reused": True,
                            },
                            max_chars=settings.mcp_max_response_chars,
                        )
                    if candidate.status == "COMPLETED":
                        completed_at = candidate.updated_at or candidate.created_at
                        if completed_at.tzinfo is None:
                            completed_at = completed_at.replace(tzinfo=UTC)
                        repos_dir = settings.repos_dir
                        has_clone = False
                        if (
                            candidate.project_id is not None
                            and _PATH_B_DIR_RE.fullmatch(candidate.project_id)
                            and repos_dir.exists()
                            and not repos_dir.is_symlink()
                            and repos_dir.is_dir()
                        ):
                            repos_resolved = repos_dir.resolve()
                            has_clone = _is_safe_path_b_clone_dir(
                                repos_resolved, repos_resolved / candidate.project_id
                            )
                        if (
                            completed_at >= reuse_cutoff
                            and candidate.project_id is not None
                            and has_clone
                            and db.get(Project, candidate.project_id) is not None
                            and (candidate.summary or {}).get("analysis_version", 1)
                            >= ANALYSIS_VERSION
                        ):
                            return cap_tool_response(
                                {
                                    "accepted": True,
                                    "job_id": candidate.id,
                                    "project_id": candidate.project_id,
                                    "status": "COMPLETED",
                                    "repository_url": candidate.repository_url,
                                    "reused": True,
                                },
                                max_chars=settings.mcp_max_response_chars,
                            )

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
            "reused": False,
        },
        max_chars=settings.mcp_max_response_chars,
    )


def attach_completed_repo_link(
    db: Session, settings: Settings, project: Project, *, commit: bool = True
) -> bool:
    """Attach a finished Path B clone to a private project created while it was still cloning.

    `create_private_project` returns `repo_link_status=PENDING` instead of blocking past the
    builder's 30 s tool limit. The private project then keeps the all-zero baseline until the
    clone completes; the first repository use after that pins the clone's baseline commit and
    allowed scope here. Returns True when the project was updated.
    """
    if project.source_type != "private_log" or project.visibility != "private":
        return False
    if project.baseline_commit and project.baseline_commit != _NULL_COMMIT:
        return False
    repo_key = _normalize_github_repo_key(project.repository_ref or "")
    if repo_key is None:
        return False
    repos_dir = settings.repos_dir
    if not repos_dir.exists() or repos_dir.is_symlink() or not repos_dir.is_dir():
        return False
    repos_resolved = repos_dir.resolve()
    jobs = db.scalars(
        select(RegistrationJob)
        .where(RegistrationJob.status == "COMPLETED", RegistrationJob.project_id.is_not(None))
        .order_by(RegistrationJob.updated_at.desc(), RegistrationJob.created_at.desc())
    ).all()
    for job in jobs:
        if _normalize_github_repo_key(job.repository_url) != repo_key:
            continue
        if job.project_id is None or not _PATH_B_DIR_RE.fullmatch(job.project_id):
            continue
        if not _is_safe_path_b_clone_dir(repos_resolved, repos_resolved / job.project_id):
            continue
        pub = db.get(Project, job.project_id)
        if pub is None or not pub.baseline_commit:
            continue
        project.baseline_commit = pub.baseline_commit
        project.allowed_scope = list(pub.allowed_scope or [])
        if commit:
            db.commit()
        else:
            db.flush()
        return True
    return False


def resolve_private_repo_link_status(
    db: Session,
    project: Project,
    *,
    repo_root: Path | None,
) -> str:
    """Return NONE, CONNECTED, PENDING, RUNNING, or FAILED for a private project's repo link."""
    # A private project created without repository_url stores the placeholder
    # "private://session-logs" (see capabilities.py). It is "no repository", not a failed
    # link; treating it as FAILED made finalize report a clone failure (step 2, 2026-12-07).
    if (
        project.source_type != "private_log"
        or not project.repository_ref
        or project.repository_ref.startswith("private://")
    ):
        return "NONE"
    if (
        repo_root is not None
        and project.baseline_commit
        and project.baseline_commit != _NULL_COMMIT
    ):
        return "CONNECTED"
    repo_key = _normalize_github_repo_key(project.repository_ref or "")
    if repo_key is None:
        return "FAILED"
    jobs = db.scalars(
        select(RegistrationJob).order_by(
            RegistrationJob.updated_at.desc(), RegistrationJob.created_at.desc()
        )
    ).all()
    for job in jobs:
        if _normalize_github_repo_key(job.repository_url) != repo_key:
            continue
        if job.status in {"PENDING", "RUNNING"}:
            return job.status
        if job.status in {"FAILED", "REJECTED"}:
            return "FAILED"
        if job.status == "COMPLETED":
            return "CONNECTED" if repo_root is not None else "FAILED"
    return "PENDING"


def resolve_private_project_repo_context(
    db: Session,
    settings: Settings,
    project: Project,
) -> tuple[Path | None, list[str]]:
    """Return (repo_root, allowed_scope) if a private project has a valid linked Path B clone."""
    if not project.repository_ref or not project.repository_ref.startswith("https://github.com/"):
        return None, []
    if not project.baseline_commit or project.baseline_commit == "0" * 40:
        return None, []
    repos_dir = settings.repos_dir
    if not repos_dir.exists() or repos_dir.is_symlink() or not repos_dir.is_dir():
        return None, []

    repo_key = _normalize_github_repo_key(project.repository_ref)
    if repo_key is None:
        return None, []

    jobs = db.scalars(
        select(RegistrationJob)
        .where(
            RegistrationJob.status == "COMPLETED",
            RegistrationJob.project_id.is_not(None),
        )
        .order_by(RegistrationJob.updated_at.desc(), RegistrationJob.created_at.desc())
    ).all()
    repos_resolved = repos_dir.resolve()
    for job in jobs:
        if _normalize_github_repo_key(job.repository_url) != repo_key:
            continue
        if job.project_id is None or not _PATH_B_DIR_RE.fullmatch(job.project_id):
            continue
        candidate = repos_resolved / job.project_id
        if _is_safe_path_b_clone_dir(repos_resolved, candidate):
            return candidate, list(project.allowed_scope or [])
    return None, []


def get_registration_status_service(
    db: Session,
    settings: Settings,
    *,
    job_id: str,
) -> dict[str, Any]:
    """Return DB-persisted status and Git-only summary for a Path B registration job."""
    job = db.get(RegistrationJob, job_id)
    if job is None:
        return {
            "error": "JOB_NOT_FOUND",
            "message": (
                "해당 등록 작업을 찾을 수 없습니다. "
                "서버 재시작으로 작업 기록이 사라졌을 수 있습니다. "
                "register_public_repo로 다시 등록하세요."
            ),
            "retry_hint": "register_public_repo로 공개 GitHub 저장소 URL을 다시 등록하세요.",
        }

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
    if job.status == "COMPLETED" and job.project_id:
        proj = db.get(Project, job.project_id)
        if proj is not None:
            capabilities, missing_inputs = compute_project_capabilities(
                proj, has_verified_log=project_has_verified_log(db, proj.id)
            )
            payload["available_capabilities"] = capabilities
            payload["missing_inputs"] = missing_inputs
    return cap_tool_response(payload, max_chars=settings.mcp_max_response_chars)
