"""Private project creation, masked log chunk submission, and hard deletion (TC-23)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import re
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.db.models import Evidence, PreviewTokenUse, Project, RegistrationJob, Source
from app.domain.capabilities import compute_project_capabilities
from app.domain.consent import normalize_consent_inputs, resolve_project_consent
from app.domain.source_kinds import (
    CONVERSATION_LOG_KINDS,
    SOURCE_KIND_CLAUDE_CODE_JSONL,
)
from app.repositories.project_repo import ProjectRepository
from app.security.masking import count_sensitive_findings, mask_sensitive_text
from app.security.project_token import generate_project_token
from app.services.contest_mcp_tools import resolve_accessible_project
from app.services.contest_repo_b import register_public_repo_service
from app.services.log_parser import (
    LogParseError,
    ParsedSessionLog,
    normalize_speaker_role,
    parse_log_content,
    stored_excerpt_source_text,
)
from app.tools.contest_mcp_common import cap_tool_response
from app.tools.git_runner import GitRunnerError, validate_public_github_url

_logger = logging.getLogger("devtrace.contest.private_logs")
_CLEANUP_LOCK = threading.Lock()
_REPO_LINK_POLL_SECONDS = 0.5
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

# Step 2 (2026-12-07): the builder agent read the budget fields as pending work ("남은 처리 단위
# 19개") and preview_truncated as a cut response. These notices state what the fields mean.
_PREVIEW_LIMITS_NOTICE = (
    "preview_truncated=true는 미리보기에 앞쪽 일부 메시지만 보여 줬다는 뜻이며 이 응답이 "
    "잘린 것이 아닙니다(응답이 잘리면 최상위에 truncated=true가 붙습니다). "
    "message_budget_truncated=true는 메시지 수 한도 때문에 일부(또는 0건)만 저장 대상이 "
    "된다는 뜻입니다. "
    "remaining_chunks·remaining_messages는 이 프로젝트에 더 올릴 수 있는 남은 업로드 한도이며 "
    "처리할 작업이 남았다는 뜻이 아닙니다."
)
_CONFIRM_LIMITS_NOTICE = (
    "truncated는 메시지 수 한도 때문에 일부(또는 0건)만 저장됐는지를 뜻하며 이 응답이 잘린 "
    "것이 아닙니다. "
    "remaining_chunks는 더 올릴 수 있는 남은 업로드 한도이며 처리할 작업이 아닙니다."
)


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
                if repo.delete_project(pid, log_dir=settings.log_dir, repos_dir=settings.repos_dir):
                    deleted_count += 1
                    purge_preview_cache_for_project(pid)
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


def is_private_project_expired(proj: Project, settings: Settings, now: datetime) -> bool:
    """True once a private project passed its retention window (cleanup may not have run yet).

    preview/confirm skip the cleanup sweep to stay write-free / single-transaction, so they
    must not accept a project the sweep would delete on its next tick.
    """
    created = proj.created_at
    if created is None:
        return False
    if created.tzinfo is None:
        created = created.replace(tzinfo=UTC)
    return created + timedelta(hours=settings.private_project_retention_hours) <= now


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


def _wait_for_registration_job(
    session_factory: sessionmaker[Session], job_id: str, wait_seconds: int
) -> RegistrationJob | None:
    """Poll a Path B job until it leaves PENDING/RUNNING or wait_seconds pass (fresh sessions)."""
    deadline = time.monotonic() + max(0, wait_seconds)
    while True:
        with session_factory() as poll_db:
            row = poll_db.get(RegistrationJob, job_id)
        if row is None or row.status not in {"PENDING", "RUNNING"}:
            return row
        if time.monotonic() >= deadline:
            return row
        time.sleep(_REPO_LINK_POLL_SECONDS)


def create_private_project_service(
    db: Session,
    settings: Settings,
    *,
    name: str,
    consent_to_external_llm: bool | None = None,
    consent_to_store_masked_excerpts: bool | None = None,
    consent_to_builder_processing: bool | None = None,
    consent_to_third_party_llm: bool | None = None,
    repository_url: str | None = None,
) -> dict[str, Any]:
    """Create a private project after explicit consent; return 1-time token."""
    _safe_cleanup_expired(db, settings)

    now = datetime.now(UTC)
    consent = normalize_consent_inputs(
        consent_to_store_masked_excerpts=consent_to_store_masked_excerpts,
        consent_to_builder_processing=consent_to_builder_processing,
        consent_to_third_party_llm=consent_to_third_party_llm,
        legacy_external_transfer_consent=consent_to_external_llm,
        legacy_scope="contest_private_log",
        now=now,
    )
    if not (consent.allows_store_masked_excerpts and consent.allows_builder_processing):
        return cap_tool_response(
            {
                "error": "CONSENT_REQUIRED",
                "message": (
                    "비공개 프로젝트 생성에는 마스킹 발췌 저장 동의"
                    "(consent_to_store_masked_excerpts=true)와 빌더 처리 동의"
                    "(consent_to_builder_processing=true)가 필요합니다."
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
    repo_link_job_id: str | None = None
    if normalized_url != "private://session-logs":
        sf = sessionmaker(bind=db.get_bind(), expire_on_commit=False)
        # The builder re-calls a tool that runs past 30 s, so never block on the whole clone:
        # enqueue it, wait a bounded time, and otherwise return PENDING (attached on first use
        # by repo_context.resolve_crosscheck_repo_context -> attach_completed_repo_link).
        reg = register_public_repo_service(
            sf,
            settings,
            repository_url=normalized_url,
            project_name=clean_name,
            run_async=True,
        )
        pub_pid = reg.get("project_id")
        repo_link_job_id = reg.get("job_id")
        if pub_pid is None and repo_link_job_id:
            job_row = _wait_for_registration_job(
                sf, str(repo_link_job_id), settings.private_repo_link_wait_seconds
            )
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

    proj = Project(
        id=project_id,
        name=clean_name,
        source_type="private_log",
        repository_ref=normalized_url,
        baseline_commit=baseline_commit,
        allowed_scope=allowed_scope,
        external_transfer_consent_at=consent.third_party_llm.timestamp,
        consent_scope="contest_private_log" if consent.allows_third_party_llm else None,
        consent_to_store_masked_excerpts=consent.store_masked_excerpts.value,
        consent_to_store_masked_excerpts_at=consent.store_masked_excerpts.timestamp,
        consent_to_builder_processing=consent.builder_processing.value,
        consent_to_builder_processing_at=consent.builder_processing.timestamp,
        consent_to_third_party_llm=consent.third_party_llm.value,
        consent_to_third_party_llm_at=consent.third_party_llm.timestamp,
        visibility="private",
        access_token_hash=token_hash,
        created_at=now,
    )
    db.add(proj)
    db.commit()

    capabilities, missing_inputs = compute_project_capabilities(proj, has_verified_log=False)
    payload: dict[str, Any] = {
        "project_id": project_id,
        "project_token": raw_token,
        "visibility": "private",
        "repository_ref": normalized_url,
        "baseline_commit": baseline_commit,
        "repo_link_status": repo_link_status,
        "available_capabilities": capabilities,
        "missing_inputs": missing_inputs,
        "consent": consent.model_dump(mode="json"),
        "expires_at": expires_at,
        "notice": _PRIVATE_LOG_NOTICE,
        "token_warning": "이 토큰은 이번 응답에서만 1회 반환되며 서버는 해시만 저장합니다.",
    }
    if repo_link_error is not None:
        payload["repo_link_error"] = repo_link_error
    if repo_link_status in {"PENDING", "RUNNING"} and repo_link_job_id:
        payload["repo_link_job_id"] = repo_link_job_id
        payload["repo_link_notice"] = (
            "저장소를 아직 내려받는 중입니다. get_registration_status(job_id)로 완료를 확인하면 "
            "이후 저장소를 쓰는 첫 호출에서 이 프로젝트에 자동으로 연결됩니다."
        )
    return cap_tool_response(payload, max_chars=settings.mcp_max_response_chars)


_SUPPORTED_SUBMIT_MODES = {"preview", "confirm"}
_PREVIEW_POLICY_VERSION = "masking-v1"
_PREVIEW_REQUIRED_ERROR: dict[str, str] = {
    "error": "PREVIEW_REQUIRED",
    "message": (
        "로그는 미리보기 확인 후에만 저장됩니다. 먼저 preview_session_log로 마스킹 결과를 "
        "사용자에게 보여 확인받은 뒤, 받은 preview_token으로 "
        'submit_session_log(mode="confirm", preview_token=...)를 호출하세요.'
    ),
}
_PREVIEW_TOKEN_REUSED_ERROR: dict[str, str] = {
    "error": "PREVIEW_TOKEN_REUSED",
    "message": "이미 사용된 미리보기 토큰입니다.",
}


def _resolve_preview_signing_key(settings: Settings) -> bytes | None:
    """Resolve HMAC signing key from environment settings only (never hardcoded)."""
    raw = (
        settings.preview_token_secret.strip()
        or settings.mcp_api_key.strip()
        or settings.local_api_key.strip()
    )
    if not raw:
        return None
    return hmac.new(raw.encode("utf-8"), b"devtrace-preview-token-v1", hashlib.sha256).digest()


def _hmac_hex(key: bytes, text_val: str) -> str:
    return hmac.new(key, text_val.encode("utf-8"), hashlib.sha256).hexdigest()


def _redaction_policy_digest(key: bytes, settings: Settings, validated_terms: list[str]) -> str:
    canonical = json.dumps(
        {
            "v": _PREVIEW_POLICY_VERSION,
            "max_chunk_chars": settings.private_log_max_chunk_chars,
            "max_messages": settings.private_log_max_messages,
            "terms": validated_terms,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return _hmac_hex(key, canonical)


_PREVIEW_CACHE_MAX_ENTRIES = 32
_PREVIEW_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class _CachedPreviewEntry:
    """Masked preview result retained in memory only for token TTL (no raw content/redact_terms)."""

    project_id: str
    source_kind: str
    log_format: str
    format_version: str | None
    messages: tuple[_PreparedMessage, ...]
    truncated: bool
    expires_at_ts: int
    # Save position the preview was prepared for. Locators embed external_id and the message
    # budget depends on the stored count, so the cached result is valid only if nothing was
    # stored in between (otherwise PREVIEW_STALE; the content path recomputes them).
    external_id: str
    existing_chunks: int
    existing_msg_count: int


_PREVIEW_CACHE: OrderedDict[str, _CachedPreviewEntry] = OrderedDict()


def _prune_expired_preview_cache_locked(now_ts: int) -> None:
    expired = [k for k, entry in _PREVIEW_CACHE.items() if now_ts > entry.expires_at_ts]
    for k in expired:
        _PREVIEW_CACHE.pop(k, None)


def _store_preview_cache(jti: str, entry: _CachedPreviewEntry, *, now_ts: int) -> None:
    with _PREVIEW_CACHE_LOCK:
        _prune_expired_preview_cache_locked(now_ts)
        _PREVIEW_CACHE[jti] = entry
        _PREVIEW_CACHE.move_to_end(jti)
        while len(_PREVIEW_CACHE) > _PREVIEW_CACHE_MAX_ENTRIES:
            _PREVIEW_CACHE.popitem(last=False)


def _get_preview_cache(jti: str, *, now_ts: int) -> _CachedPreviewEntry | None:
    with _PREVIEW_CACHE_LOCK:
        _prune_expired_preview_cache_locked(now_ts)
        return _PREVIEW_CACHE.get(jti)


def _pop_preview_cache(jti: str) -> _CachedPreviewEntry | None:
    with _PREVIEW_CACHE_LOCK:
        return _PREVIEW_CACHE.pop(jti, None)


def purge_preview_cache_for_project(project_id: str) -> int:
    """Drop cached masked previews of a deleted/expired project (deletion is immediate)."""
    with _PREVIEW_CACHE_LOCK:
        keys = [k for k, entry in _PREVIEW_CACHE.items() if entry.project_id == project_id]
        for k in keys:
            _PREVIEW_CACHE.pop(k, None)
        return len(keys)


def _issue_preview_token(
    key: bytes,
    *,
    project_id: str,
    content: str,
    log_format: str,
    validated_terms: list[str],
    settings: Settings,
    now: datetime,
) -> tuple[str, int, str, int]:
    ttl = settings.preview_token_ttl_seconds
    iat = int(now.timestamp())
    exp = iat + ttl
    jti = secrets.token_hex(16)
    payload = {
        "v": 1,
        "jti": jti,
        "pid": project_id,
        "fmt": log_format,
        "ch": _hmac_hex(key, content),
        "rp": _redaction_policy_digest(key, settings, validated_terms),
        "iat": iat,
        "exp": exp,
    }
    raw_json = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64_payload = base64.urlsafe_b64encode(raw_json).decode("ascii").rstrip("=")
    sig = hmac.new(key, b64_payload.encode("ascii"), hashlib.sha256).digest()
    b64_sig = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"{b64_payload}.{b64_sig}", ttl, jti, exp


def _verify_preview_token(
    key: bytes,
    *,
    token: str,
    project_id: str,
    content: str | None,
    log_format: str | None,
    validated_terms: list[str] | None,
    settings: Settings,
    now: datetime,
) -> tuple[str | None, int | None, dict[str, str] | None]:
    """Verify preview token integrity, expiry, project, content, format, and policy.

    One-time use is enforced by the caller against the preview_token_uses table.
    """
    parts = token.strip().split(".")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return (
            None,
            None,
            {"error": "PREVIEW_TOKEN_INVALID", "message": "유효하지 않은 미리보기 토큰입니다."},
        )
    b64_payload, b64_sig = parts
    expected_sig = (
        base64.urlsafe_b64encode(
            hmac.new(key, b64_payload.encode("ascii"), hashlib.sha256).digest()
        )
        .decode("ascii")
        .rstrip("=")
    )
    if not hmac.compare_digest(b64_sig, expected_sig):
        return (
            None,
            None,
            {"error": "PREVIEW_TOKEN_INVALID", "message": "유효하지 않은 미리보기 토큰입니다."},
        )

    try:
        padded = b64_payload + "=" * (-len(b64_payload) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except Exception:  # noqa: BLE001
        return (
            None,
            None,
            {"error": "PREVIEW_TOKEN_INVALID", "message": "유효하지 않은 미리보기 토큰입니다."},
        )

    if not isinstance(payload, dict) or payload.get("v") != 1:
        return (
            None,
            None,
            {"error": "PREVIEW_TOKEN_INVALID", "message": "유효하지 않은 미리보기 토큰입니다."},
        )

    jti = payload.get("jti")
    exp = payload.get("exp")
    if not isinstance(jti, str) or not jti or not isinstance(exp, int):
        return (
            None,
            None,
            {"error": "PREVIEW_TOKEN_INVALID", "message": "유효하지 않은 미리보기 토큰입니다."},
        )

    now_ts = int(now.timestamp())
    if now_ts > exp:
        return (
            None,
            None,
            {
                "error": "PREVIEW_TOKEN_EXPIRED",
                "message": "미리보기 토큰이 만료되었습니다. 다시 미리보기를 실행하세요.",
            },
        )

    if payload.get("pid") != project_id:
        return (
            None,
            None,
            {
                "error": "PREVIEW_PROJECT_MISMATCH",
                "message": "다른 프로젝트의 미리보기 토큰은 사용할 수 없습니다.",
            },
        )
    if content is not None:
        if payload.get("fmt") != log_format:
            return (
                None,
                None,
                {"error": "PREVIEW_FORMAT_MISMATCH", "message": "미리보기와 다른 로그 형식입니다."},
            )
        if not hmac.compare_digest(str(payload.get("ch") or ""), _hmac_hex(key, content)):
            return (
                None,
                None,
                {
                    "error": "PREVIEW_CONTENT_MISMATCH",
                    "message": "미리보기 이후 로그 본문이 변경되었습니다.",
                },
            )
        expected_rp = _redaction_policy_digest(key, settings, validated_terms or [])
        if not hmac.compare_digest(str(payload.get("rp") or ""), expected_rp):
            return (
                None,
                None,
                {
                    "error": "PREVIEW_POLICY_MISMATCH",
                    "message": "미리보기 이후 가릴 단어 또는 마스킹 정책이 변경되었습니다.",
                },
            )

    return jti, exp, None


@dataclass
class _PreparedMessage:
    locator: str
    speaker_role: str
    safe_excerpt: str
    tool_names: list[str]
    was_masked: bool


@dataclass
class _PreparedLogBatch:
    parsed: ParsedSessionLog
    source_kind: str
    log_format: str
    external_id: str
    chunk_num: int
    existing_chunks: int
    existing_msg_count: int
    remaining_budget: int
    messages: list[_PreparedMessage]
    truncated: bool
    findings_by_type: dict[str, int]
    findings_total: int
    masked_count: int


def _build_processing_disclosure(settings: Settings, proj: Project) -> dict[str, Any]:
    consent = resolve_project_consent(proj)
    third_party_active = bool(
        consent.allows_third_party_llm
        and settings.contest_llm_enabled
        and settings.llm_provider == "gemini_free"
        and bool(settings.llm_api_key.strip())
    )
    return {
        "devtrace_retention_hours": settings.private_project_retention_hours,
        "builder_processing": bool(consent.allows_builder_processing),
        "builder_retention_days": settings.builder_retention_days,
        "third_party_llm": third_party_active,
        "data_shape": "masked_excerpt",
    }


def _prepare_log_submission(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    content: str,
    log_format: str,
    redact_terms: list[str] | None,
) -> tuple[_PreparedLogBatch | None, list[str] | None, dict[str, Any] | None]:
    """Shared early-limit -> validate -> parse -> redact -> mask pipeline (zero DB writes)."""
    # Enforce size limit at the earliest boundary before parsing or DB queries.
    if len(content) > settings.private_log_max_chunk_chars:
        max_c = settings.private_log_max_chunk_chars
        return (
            None,
            None,
            {
                "error": "LOG_CHUNK_TOO_LARGE",
                "message": f"로그 조각이 최대 길이({max_c}자)를 초과했습니다.",
            },
        )

    fmt = log_format.strip()
    if fmt not in _SUPPORTED_LOG_FORMATS:
        return (
            None,
            None,
            {
                "error": "UNSUPPORTED_LOG_FORMAT",
                "message": (
                    "지원하지 않는 로그 형식입니다. claude_code_jsonl 또는 plain_text만 허용됩니다."
                ),
            },
        )

    validated_terms, term_err = _validate_redact_terms(
        redact_terms, max_terms=settings.private_redact_terms_max
    )
    if term_err is not None or validated_terms is None:
        return (
            None,
            None,
            {
                "error": "INVALID_REDACT_TERMS",
                "message": term_err or "잘못된 가릴 단어입니다.",
            },
        )

    # TC-54: limits count conversation-log chunks/messages only.
    existing_chunks = (
        db.scalar(
            select(func.count())
            .select_from(Source)
            .where(Source.project_id == project_id, Source.kind.in_(CONVERSATION_LOG_KINDS))
        )
        or 0
    )
    if existing_chunks >= settings.private_log_max_chunks:
        return (
            None,
            None,
            {
                "error": "MAX_CHUNKS_EXCEEDED",
                "message": (
                    f"프로젝트당 최대 로그 조각 수({settings.private_log_max_chunks}개)를 "
                    "초과했습니다."
                ),
            },
        )

    chunk_num = existing_chunks + 1
    external_id = f"session-{chunk_num}"
    used_external_ids = set(
        db.scalars(select(Source.external_id).where(Source.project_id == project_id)).all()
    )
    bump = chunk_num
    while external_id in used_external_ids:
        bump += 1
        external_id = f"session-{bump}"

    try:
        parsed, source_kind = parse_log_content(
            content, log_format=fmt, source_external_id=external_id
        )
    except LogParseError as exc:
        return None, None, {"error": "LOG_PARSE_ERROR", "message": str(exc)}

    existing_msg_count = (
        db.scalar(
            select(func.count())
            .select_from(Evidence)
            .join(
                Source,
                (Evidence.project_id == Source.project_id) & (Evidence.source_id == Source.id),
            )
            .where(
                Evidence.project_id == project_id,
                Source.kind.in_(CONVERSATION_LOG_KINDS),
            )
        )
        or 0
    )
    remaining_budget = max(0, settings.private_log_max_messages - existing_msg_count)
    messages_to_store = parsed.messages[:remaining_budget]
    truncated = len(messages_to_store) < len(parsed.messages)

    seen_locators = set(
        db.scalars(select(Evidence.locator).where(Evidence.project_id == project_id)).all()
    )

    prepared: list[_PreparedMessage] = []
    findings_by_type: dict[str, int] = {}
    masked_count = 0
    for msg in messages_to_store:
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

        source_text = stored_excerpt_source_text(msg.text, msg.tool_names)
        for ftype, fcount in count_sensitive_findings(source_text).items():
            findings_by_type[ftype] = findings_by_type.get(ftype, 0) + fcount

        redacted = _apply_inline_redaction(source_text, validated_terms)
        if redacted != source_text:
            findings_by_type["CUSTOM_REDACT_TERM"] = (
                findings_by_type.get("CUSTOM_REDACT_TERM", 0) + 1
            )
        masked = mask_sensitive_text(redacted)
        if masked != source_text:
            masked_count += 1
        safe_excerpt = mask_sensitive_text(masked[:400])
        prepared.append(
            _PreparedMessage(
                locator=locator,
                speaker_role=normalize_speaker_role(msg.role),
                safe_excerpt=safe_excerpt,
                tool_names=list(msg.tool_names),
                was_masked=masked != source_text,
            )
        )

    findings_total = sum(findings_by_type.values())
    batch = _PreparedLogBatch(
        parsed=parsed,
        source_kind=source_kind,
        log_format=fmt,
        external_id=external_id,
        chunk_num=chunk_num,
        existing_chunks=existing_chunks,
        existing_msg_count=existing_msg_count,
        remaining_budget=remaining_budget,
        messages=prepared,
        truncated=truncated,
        findings_by_type=findings_by_type,
        findings_total=findings_total,
        masked_count=masked_count,
    )
    return batch, validated_terms, None


def preview_session_log_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    project_token: str,
    content: str,
    log_format: str = "claude_code_jsonl",
    redact_terms: list[str] | None = None,
) -> dict[str, Any]:
    """Run parse->redact->mask with zero DB writes, zero LLM calls, and zero quota use."""
    try:
        return _preview_session_log(
            db,
            settings,
            project_id=project_id,
            project_token=project_token,
            content=content,
            log_format=log_format,
            redact_terms=redact_terms,
        )
    except Exception:  # noqa: BLE001 - never leak log content through error text
        _logger.warning("Private log preview failed unexpectedly.")
        return {
            "error": "LOG_PREVIEW_FAILED",
            "message": (
                "로그 미리보기 처리 중 오류가 발생했습니다. 형식을 확인한 뒤 다시 시도하세요."
            ),
        }


def _preview_session_log(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    project_token: str,
    content: str,
    log_format: str,
    redact_terms: list[str] | None,
) -> dict[str, Any]:
    # Early size bound before project/token or parsing work.
    if len(content) > settings.private_log_max_chunk_chars:
        return {
            "error": "LOG_CHUNK_TOO_LARGE",
            "message": (
                f"로그 조각이 최대 길이({settings.private_log_max_chunk_chars}자)를 초과했습니다."
            ),
        }

    proj = resolve_accessible_project(db, project_id, project_token)
    if (
        proj is None
        or proj.visibility != "private"
        or is_private_project_expired(proj, settings, datetime.now(UTC))
    ):
        return {"error": "PROJECT_NOT_FOUND", "message": "해당 프로젝트를 찾을 수 없습니다."}

    signing_key = _resolve_preview_signing_key(settings)
    if signing_key is None:
        return {
            "error": "PREVIEW_KEY_NOT_CONFIGURED",
            "message": "미리보기 서명 키가 환경에 설정되지 않았습니다.",
        }

    batch, validated_terms, err = _prepare_log_submission(
        db,
        settings,
        project_id=project_id,
        content=content,
        log_format=log_format,
        redact_terms=redact_terms,
    )
    if err is not None or batch is None or validated_terms is None:
        return err or {"error": "LOG_PREVIEW_FAILED", "message": "미리보기 처리에 실패했습니다."}

    masked_preview: list[dict[str, str]] = []
    used_chars = 0
    for msg in batch.messages[: settings.preview_max_messages]:
        excerpt = msg.safe_excerpt
        if masked_preview and used_chars + len(excerpt) > settings.preview_max_chars:
            break
        if len(excerpt) > settings.preview_max_chars:
            excerpt = excerpt[: settings.preview_max_chars]
        masked_preview.append(
            {
                "speaker_role": msg.speaker_role,
                "locator": msg.locator,
                "masked_excerpt": excerpt,
            }
        )
        used_chars += len(excerpt)

    preview_truncated = len(masked_preview) < len(batch.messages)
    now = datetime.now(UTC)
    token, ttl, jti, exp = _issue_preview_token(
        signing_key,
        project_id=project_id,
        content=content,
        log_format=batch.log_format,
        validated_terms=validated_terms,
        settings=settings,
        now=now,
    )
    _store_preview_cache(
        jti,
        _CachedPreviewEntry(
            project_id=project_id,
            source_kind=batch.source_kind,
            log_format=batch.log_format,
            format_version=batch.parsed.format_version,
            messages=tuple(batch.messages),
            truncated=batch.truncated,
            expires_at_ts=exp,
            external_id=batch.external_id,
            existing_chunks=batch.existing_chunks,
            existing_msg_count=batch.existing_msg_count,
        ),
        now_ts=int(now.timestamp()),
    )
    return cap_tool_response(
        {
            "project_id": project_id,
            "log_format": batch.log_format,
            "masked_preview": masked_preview,
            "findings": {
                "total": batch.findings_total,
                "by_type": batch.findings_by_type,
            },
            "truncation": {
                "message_budget_truncated": batch.truncated,
                "total_parsed_messages": len(batch.parsed.messages),
                "would_store_messages": len(batch.messages),
                "preview_messages_shown": len(masked_preview),
                "preview_truncated": preview_truncated,
                "remaining_chunks": max(0, settings.private_log_max_chunks - batch.chunk_num),
                "remaining_messages": max(0, batch.remaining_budget - len(batch.messages)),
            },
            "limits_notice": _PREVIEW_LIMITS_NOTICE,
            "processing_disclosure": _build_processing_disclosure(settings, proj),
            "preview_token": token,
            "expires_in_seconds": ttl,
            "notice": _PRIVATE_LOG_NOTICE,
        },
        max_chars=settings.mcp_max_response_chars,
    )


def submit_session_log_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    project_token: str,
    content: str | None = None,
    log_format: str = "claude_code_jsonl",
    redact_terms: list[str] | None = None,
    mode: str = "confirm",
    preview_token: str | None = None,
) -> dict[str, Any]:
    """Store masked Evidence excerpts only after a confirmed preview (raw logs never kept).

    mode="preview" delegates to preview_session_log_service (zero DB writes).
    mode="confirm" verifies the 1-time preview_token and stores in a single transaction,
    using the server's masked preview cache when content is omitted (or verifying content
    against the token HMAC when content is provided).
    The unconfirmed legacy mode="submit" was removed (owner approval, 2026-12-06): it and a
    confirm without preview_token return PREVIEW_REQUIRED with zero writes.
    """
    normalized_mode = (mode or "confirm").strip().lower()
    if normalized_mode == "submit":
        return dict(_PREVIEW_REQUIRED_ERROR)
    if normalized_mode not in _SUPPORTED_SUBMIT_MODES:
        return {
            "error": "INVALID_MODE",
            "message": "mode는 preview 또는 confirm이어야 합니다.",
        }
    if normalized_mode == "preview":
        if content is None:
            return {
                "error": "CONTENT_REQUIRED",
                "message": '미리보기(mode="preview")에는 content가 필요합니다.',
            }
        return preview_session_log_service(
            db,
            settings,
            project_id=project_id,
            project_token=project_token,
            content=content,
            log_format=log_format,
            redact_terms=redact_terms,
        )
    try:
        return _submit_session_log(
            db,
            settings,
            project_id=project_id,
            project_token=project_token,
            content=content,
            log_format=log_format,
            redact_terms=redact_terms,
            preview_token=preview_token,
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
    content: str | None,
    log_format: str,
    redact_terms: list[str] | None,
    preview_token: str | None,
) -> dict[str, Any]:
    # Early size bound before cleanup, token lookup, or parsing.
    if content is not None and len(content) > settings.private_log_max_chunk_chars:
        return {
            "error": "LOG_CHUNK_TOO_LARGE",
            "message": (
                f"로그 조각이 최대 길이({settings.private_log_max_chunk_chars}자)를 초과했습니다."
            ),
        }

    # Expired projects are swept by the periodic cleanup loop; confirm stays a single
    # transaction and only rejects a project already past retention (below).
    proj = resolve_accessible_project(db, project_id, project_token)
    if (
        proj is None
        or proj.visibility != "private"
        or is_private_project_expired(proj, settings, datetime.now(UTC))
    ):
        return {"error": "PROJECT_NOT_FOUND", "message": "해당 프로젝트를 찾을 수 없습니다."}

    if not preview_token or not preview_token.strip():
        return dict(_PREVIEW_REQUIRED_ERROR)
    signing_key = _resolve_preview_signing_key(settings)
    if signing_key is None:
        return {
            "error": "PREVIEW_KEY_NOT_CONFIGURED",
            "message": "미리보기 서명 키가 환경에 설정되지 않았습니다.",
        }

    fmt: str | None = None
    validated_terms: list[str] | None = None
    if content is not None:
        fmt = log_format.strip()
        if fmt not in _SUPPORTED_LOG_FORMATS:
            return {
                "error": "UNSUPPORTED_LOG_FORMAT",
                "message": (
                    "지원하지 않는 로그 형식입니다. "
                    "claude_code_jsonl 또는 plain_text만 허용됩니다."
                ),
            }
        validated_terms, term_err = _validate_redact_terms(
            redact_terms, max_terms=settings.private_redact_terms_max
        )
        if term_err is not None or validated_terms is None:
            return {
                "error": "INVALID_REDACT_TERMS",
                "message": term_err or "잘못된 가릴 단어입니다.",
            }

    now = datetime.now(UTC)
    jti, exp, token_err = _verify_preview_token(
        signing_key,
        token=preview_token,
        project_id=project_id,
        content=content,
        log_format=fmt,
        validated_terms=validated_terms,
        settings=settings,
        now=now,
    )
    if token_err is not None or jti is None or exp is None:
        return token_err or {
            "error": "PREVIEW_TOKEN_INVALID",
            "message": "유효하지 않은 미리보기 토큰입니다.",
        }
    if db.get(PreviewTokenUse, jti) is not None:
        return dict(_PREVIEW_TOKEN_REUSED_ERROR)

    token_use = PreviewTokenUse(
        jti=jti,
        project_id=project_id,
        expires_at=datetime.fromtimestamp(exp, tz=UTC),
        used_at=now,
    )
    try:
        result = _store_prepared_log(
            db,
            settings,
            project_id=project_id,
            content=content,
            log_format=fmt or log_format,
            redact_terms=redact_terms,
            jti=jti,
            token_use=token_use,
            now=now,
        )
    except IntegrityError:
        # A concurrent confirm of the same token committed first (primary key on jti).
        db.rollback()
        return dict(_PREVIEW_TOKEN_REUSED_ERROR)

    if "error" not in result:
        _pop_preview_cache(jti)
    return result


def _prepare_log_submission_from_cache(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    cached: _CachedPreviewEntry,
) -> tuple[
    str,
    str | None,
    str,
    int,
    int,
    int,
    list[_PreparedMessage],
    bool,
    int,
    dict[str, Any] | None,
]:
    """Re-apply current DB chunk/message/locator state to cached masked messages."""
    existing_chunks = (
        db.scalar(
            select(func.count())
            .select_from(Source)
            .where(Source.project_id == project_id, Source.kind.in_(CONVERSATION_LOG_KINDS))
        )
        or 0
    )
    if existing_chunks >= settings.private_log_max_chunks:
        return (
            "",
            None,
            "",
            0,
            0,
            0,
            [],
            False,
            0,
            {
                "error": "MAX_CHUNKS_EXCEEDED",
                "message": (
                    f"프로젝트당 최대 로그 조각 수({settings.private_log_max_chunks}개)를 "
                    "초과했습니다."
                ),
            },
        )

    chunk_num = existing_chunks + 1
    external_id = f"session-{chunk_num}"
    used_external_ids = set(
        db.scalars(select(Source.external_id).where(Source.project_id == project_id)).all()
    )
    bump = chunk_num
    while external_id in used_external_ids:
        bump += 1
        external_id = f"session-{bump}"

    existing_msg_count = (
        db.scalar(
            select(func.count())
            .select_from(Evidence)
            .join(
                Source,
                (Evidence.project_id == Source.project_id) & (Evidence.source_id == Source.id),
            )
            .where(
                Evidence.project_id == project_id,
                Source.kind.in_(CONVERSATION_LOG_KINDS),
            )
        )
        or 0
    )
    if (
        external_id != cached.external_id
        or existing_chunks != cached.existing_chunks
        or existing_msg_count != cached.existing_msg_count
    ):
        return (
            "",
            None,
            "",
            0,
            0,
            0,
            [],
            False,
            0,
            {
                "error": "PREVIEW_STALE",
                "message": (
                    "미리보기 뒤에 다른 로그 조각이 먼저 저장되어 이 미리보기를 그대로 저장할 수 "
                    "없습니다. 미리보기를 다시 실행하거나 content를 함께 전송하세요."
                ),
            },
        )
    remaining_budget = max(0, settings.private_log_max_messages - existing_msg_count)
    sliced = list(cached.messages[:remaining_budget])
    truncated = cached.truncated or (len(sliced) < len(cached.messages))

    seen_locators = set(
        db.scalars(select(Evidence.locator).where(Evidence.project_id == project_id)).all()
    )
    messages: list[_PreparedMessage] = []
    masked_count = 0
    for msg in sliced:
        locator = msg.locator
        if locator in seen_locators:
            locator = f"{locator}@{external_id}"
            suffix = 2
            while locator in seen_locators:
                locator = f"{locator.rsplit('@', 1)[0]}@{external_id}.{suffix}"
                suffix += 1
        seen_locators.add(locator)
        if msg.was_masked:
            masked_count += 1
        if locator == msg.locator:
            messages.append(msg)
        else:
            messages.append(
                _PreparedMessage(
                    locator=locator,
                    speaker_role=msg.speaker_role,
                    safe_excerpt=msg.safe_excerpt,
                    tool_names=list(msg.tool_names),
                    was_masked=msg.was_masked,
                )
            )

    return (
        cached.source_kind,
        cached.format_version,
        external_id,
        chunk_num,
        existing_chunks,
        existing_msg_count,
        messages,
        truncated,
        masked_count,
        None,
    )


def _store_prepared_log(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    content: str | None,
    log_format: str,
    redact_terms: list[str] | None,
    jti: str,
    token_use: PreviewTokenUse,
    now: datetime,
) -> dict[str, Any]:
    """Record the token use and the masked Evidence in one transaction (all or nothing)."""
    if content is None:
        cached = _get_preview_cache(jti, now_ts=int(now.timestamp()))
        if cached is None or cached.project_id != project_id:
            return {
                "error": "PREVIEW_TOKEN_EXPIRED",
                "message": (
                    "미리보기 보관 정보가 만료되었거나 서버 재시작·상한 초과로 제거되었습니다. "
                    "미리보기를 다시 실행하거나 content를 함께 전송하세요."
                ),
            }
        (
            source_kind,
            format_version,
            external_id,
            chunk_num,
            existing_chunks,
            existing_msg_count,
            messages,
            truncated,
            masked_count,
            err,
        ) = _prepare_log_submission_from_cache(
            db,
            settings,
            project_id=project_id,
            cached=cached,
        )
        if err is not None:
            return err
    else:
        batch, _, err = _prepare_log_submission(
            db,
            settings,
            project_id=project_id,
            content=content,
            log_format=log_format,
            redact_terms=redact_terms,
        )
        if err is not None or batch is None:
            return err or {"error": "LOG_SUBMIT_FAILED", "message": "로그 처리에 실패했습니다."}
        source_kind = batch.source_kind
        format_version = batch.parsed.format_version
        external_id = batch.external_id
        chunk_num = batch.chunk_num
        existing_chunks = batch.existing_chunks
        existing_msg_count = batch.existing_msg_count
        messages = batch.messages
        truncated = batch.truncated
        masked_count = batch.masked_count

    # Drop expired token-use rows (a replay of them already fails the exp check), then mark
    # this token used in the same transaction as the stored excerpts.
    db.execute(delete(PreviewTokenUse).where(PreviewTokenUse.expires_at < now))
    db.add(token_use)

    if not messages:
        db.commit()
        return cap_tool_response(
            {
                "project_id": project_id,
                "stored_messages": 0,
                "total_messages": existing_msg_count,
                "remaining_chunks": max(0, settings.private_log_max_chunks - existing_chunks),
                "masked_count": 0,
                "truncated": True,
                "limits_notice": _CONFIRM_LIMITS_NOTICE,
            },
            max_chars=settings.mcp_max_response_chars,
        )

    src = Source(
        id=f"src-{secrets.token_hex(8)}",
        project_id=project_id,
        kind=source_kind,
        external_id=external_id,
        version=format_version,
    )
    db.add(src)
    db.flush()

    next_seq = (
        db.scalar(
            select(func.coalesce(func.max(Evidence.seq), 0)).where(
                Evidence.project_id == project_id
            )
        )
        or 0
    )
    for offset, msg in enumerate(messages, start=1):
        content_hash = hashlib.sha256(msg.safe_excerpt.encode("utf-8")).hexdigest()
        db.add(
            Evidence(
                id=f"ev-{secrets.token_hex(8)}",
                project_id=project_id,
                source_id=src.id,
                locator=msg.locator,
                safe_excerpt=msg.safe_excerpt,
                content_hash=content_hash,
                seq=next_seq + offset,
                speaker_role=msg.speaker_role,
                tool_names_json=msg.tool_names,
            )
        )
    db.commit()

    return cap_tool_response(
        {
            "project_id": project_id,
            "source_id": src.id,
            "stored_messages": len(messages),
            "total_messages": existing_msg_count + len(messages),
            "remaining_chunks": max(0, settings.private_log_max_chunks - chunk_num),
            "masked_count": masked_count,
            "truncated": truncated,
            "confirmed": True,
            "limits_notice": _CONFIRM_LIMITS_NOTICE,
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
        purge_preview_cache_for_project(project_id)
        _checkpoint_sqlite_wal(db, settings)

    return cap_tool_response(
        {"deleted": deleted, "project_id": project_id},
        max_chars=settings.mcp_max_response_chars,
    )


def apply_inline_redaction(text_val: str, terms: list[str]) -> str:
    """Apply case-insensitive user redact_terms replacement before masking."""
    return _apply_inline_redaction(text_val, terms)


def issue_local_preview_token(
    settings: Settings,
    proj: Project,
    *,
    content: str,
    log_format: str = SOURCE_KIND_CLAUDE_CODE_JSONL,
    redact_terms: list[str] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    """Issue a 1-time HMAC preview_token and processing_disclosure for local HTTP preview."""
    signing_key = _resolve_preview_signing_key(settings)
    if signing_key is None:
        return None, {
            "error": "PREVIEW_KEY_NOT_CONFIGURED",
            "message": "미리보기 서명 키가 환경에 설정되지 않았습니다.",
        }
    validated_terms, term_err = _validate_redact_terms(
        redact_terms, max_terms=settings.private_redact_terms_max
    )
    if term_err is not None or validated_terms is None:
        return None, {
            "error": "INVALID_REDACT_TERMS",
            "message": term_err or "잘못된 가릴 단어입니다.",
        }
    now = datetime.now(UTC)
    token, ttl, _, _ = _issue_preview_token(
        signing_key,
        project_id=proj.id,
        content=content,
        log_format=log_format,
        validated_terms=validated_terms,
        settings=settings,
        now=now,
    )
    consent = resolve_project_consent(proj)
    third_party_active = bool(
        consent.allows_third_party_llm
        and (settings.contest_llm_enabled if settings.profile == "contest" else True)
        and settings.llm_provider != "mock"
        and bool(settings.llm_api_key.strip())
    )
    disclosure = {
        "devtrace_retention_hours": settings.private_project_retention_hours
        if settings.profile == "contest"
        else None,
        "builder_processing": bool(consent.allows_builder_processing),
        "builder_retention_days": settings.builder_retention_days
        if consent.allows_builder_processing
        else 0,
        "third_party_llm": third_party_active,
        "data_shape": "masked_excerpt",
    }
    return {
        "preview_token": token,
        "expires_in_seconds": ttl,
        "processing_disclosure": disclosure,
        "notice": _PRIVATE_LOG_NOTICE,
    }, None


def verify_local_preview_token(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    content: str,
    log_format: str = SOURCE_KIND_CLAUDE_CODE_JSONL,
    redact_terms: list[str] | None = None,
    preview_token: str | None,
) -> tuple[PreviewTokenUse | None, dict[str, str] | None]:
    """Verify a 1-time preview_token for local HTTP source confirm (replay-protected)."""
    if not preview_token or not preview_token.strip():
        return None, dict(_PREVIEW_REQUIRED_ERROR)
    signing_key = _resolve_preview_signing_key(settings)
    if signing_key is None:
        return None, {
            "error": "PREVIEW_KEY_NOT_CONFIGURED",
            "message": "미리보기 서명 키가 환경에 설정되지 않았습니다.",
        }
    validated_terms, term_err = _validate_redact_terms(
        redact_terms, max_terms=settings.private_redact_terms_max
    )
    if term_err is not None or validated_terms is None:
        return None, {
            "error": "INVALID_REDACT_TERMS",
            "message": term_err or "잘못된 가릴 단어입니다.",
        }
    now = datetime.now(UTC)
    jti, exp, token_err = _verify_preview_token(
        signing_key,
        token=preview_token,
        project_id=project_id,
        content=content,
        log_format=log_format,
        validated_terms=validated_terms,
        settings=settings,
        now=now,
    )
    if token_err is not None or jti is None or exp is None:
        return None, token_err or {
            "error": "PREVIEW_TOKEN_INVALID",
            "message": "유효하지 않은 미리보기 토큰입니다.",
        }
    if db.get(PreviewTokenUse, jti) is not None:
        return None, dict(_PREVIEW_TOKEN_REUSED_ERROR)
    return (
        PreviewTokenUse(
            jti=jti,
            project_id=project_id,
            expires_at=datetime.fromtimestamp(exp, tz=UTC),
            used_at=now,
        ),
        None,
    )
