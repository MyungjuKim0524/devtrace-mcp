"""Private project creation, masked log chunk submission, and hard deletion (TC-23)."""

from __future__ import annotations

import hashlib
import logging
import re
import secrets
import threading
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.db.models import Evidence, Project, RegistrationJob, Source
from app.domain.source_kinds import SOURCE_KIND_CLAUDE_CODE_JSONL, SOURCE_KIND_PLAIN_TEXT_LOG
from app.repositories.project_repo import ProjectRepository
from app.security.masking import mask_sensitive_text
from app.security.project_token import generate_project_token
from app.services.contest_mcp_tools import resolve_accessible_project
from app.services.contest_repo_b import register_public_repo_service
from app.services.log_parser import (
    LogParseError,
    normalize_speaker_role,
    parse_claude_code_jsonl,
    parse_plain_text_log,
)
from app.tools.contest_mcp_common import cap_tool_response
from app.tools.git_runner import GitRunnerError, validate_public_github_url

_logger = logging.getLogger("devtrace.contest.private_logs")
_CLEANUP_LOCK = threading.Lock()
_CLEANUP_STATS: dict[str, Any] = {
    "deleted_total": 0,
    "failed_total": 0,
    "consecutive_failures": 0,
    "last_error_code": None,
    "last_run_at": None,
}


def get_private_cleanup_stats() -> dict[str, Any]:
    """Return non-sensitive retention cleanup counters for observability."""
    with _CLEANUP_LOCK:
        return dict(_CLEANUP_STATS)

_PRIVATE_LOG_NOTICE = (
    "제출한 로그는 마스킹 후 근거로만 저장되고 원문은 보관하지 않습니다. "
    "보관 기간 후 자동 삭제되며 delete_private_project로 즉시 삭제할 수 있습니다."
)
_SUPPORTED_LOG_FORMATS = {"claude_code_jsonl", "plain_text"}


def _checkpoint_sqlite_wal(db: Session, settings: Settings) -> None:
    if settings.profile != "contest" or not settings.db_url.startswith("sqlite"):
        return
    try:
        db.execute(text("PRAGMA wal_checkpoint(TRUNCATE)"))
    except Exception:
        _logger.warning("SQLite WAL checkpoint skipped after private project deletion.")


def cleanup_expired_private_projects(
    db: Session,
    settings: Settings,
    *,
    now: datetime | None = None,
) -> int:
    """Hard-delete expired private projects (created_at + retention_hours <= now)."""
    with _CLEANUP_LOCK:
        current = now or datetime.now(UTC)
        cutoff = current - timedelta(hours=settings.private_project_retention_hours)
        expired_ids = db.scalars(
            select(Project.id).where(
                Project.visibility == "private",
                Project.created_at <= cutoff,
            )
        ).all()
        _CLEANUP_STATS["last_run_at"] = current.isoformat()
        if not expired_ids:
            return 0

        repo = ProjectRepository(db)
        deleted_count = 0
        failed_in_run = 0
        last_err: str | None = None
        for pid in expired_ids:
            try:
                if repo.delete_project(
                    pid, log_dir=settings.log_dir, repos_dir=settings.repos_dir
                ):
                    deleted_count += 1
            except Exception as exc:  # noqa: BLE001
                db.rollback()
                failed_in_run += 1
                last_err = type(exc).__name__
                _logger.warning(
                    "Failed to delete an expired private project during cleanup (%s).",
                    last_err,
                )

        _CLEANUP_STATS["deleted_total"] += deleted_count
        if failed_in_run > 0:
            _CLEANUP_STATS["failed_total"] += failed_in_run
            _CLEANUP_STATS["consecutive_failures"] += 1
            _CLEANUP_STATS["last_error_code"] = last_err
        elif deleted_count > 0:
            _CLEANUP_STATS["consecutive_failures"] = 0
            _CLEANUP_STATS["last_error_code"] = None

        if deleted_count > 0:
            _checkpoint_sqlite_wal(db, settings)
            _logger.info("Cleaned up %d expired private project(s).", deleted_count)
        return deleted_count


def _safe_cleanup_expired(db: Session, settings: Settings) -> None:
    try:
        cleanup_expired_private_projects(db, settings)
    except Exception:
        _logger.warning("Expired private project cleanup failed.")


def _validate_redact_terms(
    redact_terms: list[str] | None, *, max_terms: int
) -> tuple[list[str] | None, str | None]:
    if redact_terms is None:
        return [], None
    if len(redact_terms) > max_terms:
        return None, f"가릴 단어는 최대 {max_terms}개까지 지정할 수 있습니다."

    cleaned: list[str] = []
    for term in redact_terms:
        if not isinstance(term, str):
            return None, "가릴 단어는 문자열이어야 합니다."
        stripped = term.strip()
        if len(stripped) < 2 or len(stripped) > 50:
            return None, "가릴 단어는 2자 이상 50자 이하여야 합니다."
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in stripped):
            return None, "가릴 단어에는 제어 문자를 포함할 수 없습니다."
        cleaned.append(stripped)
    cleaned.sort(key=len, reverse=True)
    return cleaned, None


def _apply_inline_redaction(text_val: str, terms: list[str]) -> str:
    result = text_val
    for term in terms:
        result = re.sub(re.escape(term), "[REDACTED]", result, flags=re.IGNORECASE)
    return result


def create_private_project_service(
    db: Session,
    settings: Settings,
    *,
    name: str,
    consent_to_external_llm: bool,
    repository_url: str | None = None,
) -> dict[str, Any]:
    """Create a private project after explicit external LLM consent; return 1-time token."""
    _safe_cleanup_expired(db, settings)

    if consent_to_external_llm is not True:
        return cap_tool_response(
            {
                "error": "CONSENT_REQUIRED",
                "message": (
                    "비공개 프로젝트 생성에는 외부 모델 전송 동의"
                    "(consent_to_external_llm=true)가 필요합니다."
                ),
                "notice": _PRIVATE_LOG_NOTICE,
            },
            max_chars=settings.mcp_max_response_chars,
        )

    clean_name = mask_sensitive_text(name.strip())[:120]
    if not clean_name:
        return {"error": "INVALID_NAME", "message": "프로젝트 이름은 비어 있을 수 없습니다."}

    normalized_url = "private://session-logs"
    if repository_url is not None and repository_url.strip():
        try:
            normalized_url = validate_public_github_url(repository_url.strip())
        except GitRunnerError:
            return {
                "error": "INVALID_REPOSITORY_URL",
                "message": (
                    "공개 GitHub 저장소 URL(https://github.com/<owner>/<repo>)만 허용됩니다."
                ),
            }

    now = datetime.now(UTC)
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    today_count = (
        db.scalar(
            select(func.count())
            .select_from(Project)
            .where(Project.visibility == "private", Project.created_at >= day_start)
        )
        or 0
    )
    if today_count >= settings.private_project_daily_limit:
        return {
            "error": "DAILY_LIMIT_EXCEEDED",
            "message": (
                f"일일 비공개 프로젝트 생성 상한({settings.private_project_daily_limit}건)을 "
                "초과했습니다."
            ),
        }

    project_id = f"prv-{secrets.token_hex(12)}"
    raw_token, token_hash = generate_project_token()
    expires_at = (now + timedelta(hours=settings.private_project_retention_hours)).isoformat()

    baseline_commit = "0" * 40
    allowed_scope: list[str] = []
    repo_link_status = "NONE"
    repo_link_error: str | None = None
    if normalized_url != "private://session-logs":
        sf = sessionmaker(bind=db.get_bind(), expire_on_commit=False)
        reg = register_public_repo_service(
            sf,
            settings,
            repository_url=normalized_url,
            project_name=clean_name,
            run_async=False,
        )
        pub_pid = reg.get("project_id")
        if pub_pid is None and reg.get("job_id"):
            job_row = db.get(RegistrationJob, reg["job_id"])
            if job_row is not None and job_row.status == "COMPLETED":
                pub_pid = job_row.project_id
            elif job_row is not None:
                repo_link_status = job_row.status
                repo_link_error = job_row.error_code
        if pub_pid is not None:
            pub_proj = db.get(Project, pub_pid)
            if pub_proj is not None and (settings.repos_dir / pub_pid).is_dir():
                baseline_commit = pub_proj.baseline_commit
                allowed_scope = list(pub_proj.allowed_scope or [])
                repo_link_status = "CONNECTED"
            else:
                repo_link_status = "FAILED"
                repo_link_error = "CLONE_DIR_MISSING"
        elif repo_link_status == "NONE":
            repo_link_status = str(reg.get("status") or "FAILED")
            repo_link_error = str(reg.get("error") or "REPO_LINK_FAILED")

    db.add(
        Project(
            id=project_id,
            name=clean_name,
            source_type="private_log",
            repository_ref=normalized_url,
            baseline_commit=baseline_commit,
            allowed_scope=allowed_scope,
            external_transfer_consent_at=now,
            consent_scope="contest_private_log",
            visibility="private",
            access_token_hash=token_hash,
            created_at=now,
        )
    )
    db.commit()

    payload: dict[str, Any] = {
        "project_id": project_id,
        "project_token": raw_token,
        "visibility": "private",
        "repository_ref": normalized_url,
        "baseline_commit": baseline_commit,
        "repo_link_status": repo_link_status,
        "expires_at": expires_at,
        "notice": _PRIVATE_LOG_NOTICE,
        "token_warning": "이 토큰은 이번 응답에서만 1회 반환되며 서버는 해시만 저장합니다.",
    }
    if repo_link_error is not None:
        payload["repo_link_error"] = repo_link_error
    return cap_tool_response(payload, max_chars=settings.mcp_max_response_chars)


def submit_session_log_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    project_token: str,
    content: str,
    log_format: str = "claude_code_jsonl",
    redact_terms: list[str] | None = None,
) -> dict[str, Any]:
    """Parse, redact, mask, and store masked Evidence excerpts without keeping raw logs.

    Any unexpected error is rolled back and reported without details: exception text
    could otherwise carry fragments of the submitted log back to the client (TC-23 review).
    """
    try:
        return _submit_session_log(
            db,
            settings,
            project_id=project_id,
            project_token=project_token,
            content=content,
            log_format=log_format,
            redact_terms=redact_terms,
        )
    except Exception:  # noqa: BLE001 - never leak log content through error text
        db.rollback()
        _logger.warning("Private log submission failed unexpectedly.")
        return {
            "error": "LOG_SUBMIT_FAILED",
            "message": "로그 처리 중 오류가 발생했습니다. 형식을 확인한 뒤 다시 제출하세요.",
        }


def _submit_session_log(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    project_token: str,
    content: str,
    log_format: str,
    redact_terms: list[str] | None,
) -> dict[str, Any]:
    _safe_cleanup_expired(db, settings)

    proj = resolve_accessible_project(db, project_id, project_token)
    if proj is None or proj.visibility != "private":
        return {"error": "PROJECT_NOT_FOUND", "message": "해당 프로젝트를 찾을 수 없습니다."}

    fmt = log_format.strip()
    if fmt not in _SUPPORTED_LOG_FORMATS:
        return {
            "error": "UNSUPPORTED_LOG_FORMAT",
            "message": (
                "지원하지 않는 로그 형식입니다. claude_code_jsonl 또는 plain_text만 허용됩니다."
            ),
        }

    if len(content) > settings.private_log_max_chunk_chars:
        return {
            "error": "LOG_CHUNK_TOO_LARGE",
            "message": (
                f"로그 조각이 최대 길이({settings.private_log_max_chunk_chars}자)를 초과했습니다."
            ),
        }

    validated_terms, term_err = _validate_redact_terms(
        redact_terms, max_terms=settings.private_redact_terms_max
    )
    if term_err is not None or validated_terms is None:
        return {"error": "INVALID_REDACT_TERMS", "message": term_err or "잘못된 가릴 단어입니다."}

    existing_chunks = (
        db.scalar(
            select(func.count()).select_from(Source).where(Source.project_id == project_id)
        )
        or 0
    )
    if existing_chunks >= settings.private_log_max_chunks:
        return {
            "error": "MAX_CHUNKS_EXCEEDED",
            "message": (
                f"프로젝트당 최대 로그 조각 수({settings.private_log_max_chunks}개)를 "
                "초과했습니다."
            ),
        }

    chunk_num = existing_chunks + 1
    external_id = f"session-{chunk_num}"
    try:
        if fmt == "claude_code_jsonl":
            parsed = parse_claude_code_jsonl(content)
            source_kind = SOURCE_KIND_CLAUDE_CODE_JSONL
        else:
            parsed = parse_plain_text_log(content, source_external_id=external_id)
            source_kind = SOURCE_KIND_PLAIN_TEXT_LOG
    except LogParseError as exc:
        return {"error": "LOG_PARSE_ERROR", "message": str(exc)}

    existing_msg_count = (
        db.scalar(
            select(func.count()).select_from(Evidence).where(Evidence.project_id == project_id)
        )
        or 0
    )
    remaining_budget = max(0, settings.private_log_max_messages - existing_msg_count)
    messages_to_store = parsed.messages[:remaining_budget]
    truncated = len(messages_to_store) < len(parsed.messages)

    if not messages_to_store:
        return cap_tool_response(
            {
                "project_id": project_id,
                "stored_messages": 0,
                "total_messages": existing_msg_count,
                "remaining_chunks": max(0, settings.private_log_max_chunks - existing_chunks),
                "masked_count": 0,
                "truncated": True,
            },
            max_chars=settings.mcp_max_response_chars,
        )

    src = Source(
        id=f"src-{secrets.token_hex(8)}",
        project_id=project_id,
        kind=source_kind,
        external_id=external_id,
        version=parsed.format_version,
    )
    db.add(src)
    db.flush()

    # Locators must stay unique across chunks: run_persistence links extracted events to
    # evidence by locator. JSONL lines without a uuid fall back to "line-N", which restarts
    # in every chunk of the same session, so qualify those with the chunk id, and suffix
    # any remaining collision (e.g. the same message pasted twice) with the chunk id.
    seen_locators = set(
        db.scalars(select(Evidence.locator).where(Evidence.project_id == project_id)).all()
    )

    next_seq = (
        db.scalar(
            select(func.coalesce(func.max(Evidence.seq), 0)).where(
                Evidence.project_id == project_id
            )
        )
        or 0
    )
    masked_count = 0
    for offset, msg in enumerate(messages_to_store, start=1):
        locator = msg.locator
        if source_kind == SOURCE_KIND_CLAUDE_CODE_JSONL and msg.message_id.startswith("line-"):
            locator = f"log:{parsed.session_id}#{external_id}-{msg.message_id}"
        locator = mask_sensitive_text(locator)
        if locator in seen_locators:
            locator = f"{locator}@{external_id}"
            suffix = 2
            while locator in seen_locators:
                locator = f"{locator.rsplit('@', 1)[0]}@{external_id}.{suffix}"
                suffix += 1
        seen_locators.add(locator)
        redacted = _apply_inline_redaction(msg.text, validated_terms)
        masked = mask_sensitive_text(redacted)
        if masked != msg.text:
            masked_count += 1
        safe_excerpt = mask_sensitive_text(masked[:400])
        content_hash = hashlib.sha256(safe_excerpt.encode("utf-8")).hexdigest()
        db.add(
            Evidence(
                id=f"ev-{secrets.token_hex(8)}",
                project_id=project_id,
                source_id=src.id,
                locator=locator,
                safe_excerpt=safe_excerpt,
                content_hash=content_hash,
                seq=next_seq + offset,
                speaker_role=normalize_speaker_role(msg.role),
                tool_names_json=list(msg.tool_names),
            )
        )
    db.commit()

    return cap_tool_response(
        {
            "project_id": project_id,
            "source_id": src.id,
            "stored_messages": len(messages_to_store),
            "total_messages": existing_msg_count + len(messages_to_store),
            "remaining_chunks": max(0, settings.private_log_max_chunks - chunk_num),
            "masked_count": masked_count,
            "truncated": truncated,
        },
        max_chars=settings.mcp_max_response_chars,
    )


def delete_private_project_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    project_token: str,
) -> dict[str, Any]:
    """Hard-delete a private project after verifying project_token; deny demo/public_repo."""
    _safe_cleanup_expired(db, settings)

    proj = resolve_accessible_project(db, project_id, project_token)
    if proj is None or proj.visibility != "private":
        return {"error": "PROJECT_NOT_FOUND", "message": "해당 프로젝트를 찾을 수 없습니다."}

    deleted = ProjectRepository(db).delete_project(
        project_id, log_dir=settings.log_dir, repos_dir=settings.repos_dir
    )
    if deleted:
        _checkpoint_sqlite_wal(db, settings)

    return cap_tool_response(
        {"deleted": deleted, "project_id": project_id},
        max_chars=settings.mcp_max_response_chars,
    )
