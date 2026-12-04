"""Async server-side LLM investigation for contest private log projects (TC-24 / ADR-020)."""

from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.agent.harness import ExecutionBudget
from app.agent.investigation_loop import run_investigation
from app.core.config import Settings
from app.db.models import AgentRun, Evidence, InvestigationJob, LlmUsageDaily, Project
from app.interfaces.llm import LLMClient
from app.security.masking import mask_sensitive_text
from app.services.contest_mcp_tools import resolve_accessible_project
from app.services.contest_private_logs import cleanup_expired_private_projects
from app.services.contest_repo_b import resolve_private_project_repo_context
from app.services.llm_factory import (
    ContestProfileLLMDisabledError,
    LLMProjectContext,
    build_llm_client,
)
from app.services.llm_guard import SensitiveDataBlockedError
from app.services.run_persistence import (
    build_unanalyzed_locator_windows,
    count_project_evidence_analysis,
    persist_investigation_outcome,
)
from app.tools.contest_mcp_common import cap_tool_response
from app.tools.mcp_adapter import build_default_p0_registry
from app.tools.scope_guard import ToolScopeContext
from app.trace.db_sink import CompositeTraceSink
from app.trace.jsonl_sink import JsonlTraceSink

_logger = logging.getLogger("devtrace.contest.investigation")

_GLOBAL_SCOPE_KEY = "__global__"
_DEFAULT_GOAL = "대화 로그 기반 개발 의사결정·사건 조사"
_STATUS_LABELS: dict[str, str] = {
    "PENDING": "대기 중",
    "RUNNING": "분석 중",
    "COMPLETED": "완료",
    "FAILED": "실패",
}

_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="contest-inv")
_START_LOCK = threading.Lock()
_QUOTA_LOCK = threading.Lock()


def _safe_cleanup_expired(db: Session, settings: Settings) -> None:
    try:
        cleanup_expired_private_projects(db, settings)
    except Exception:
        _logger.warning("Expired private project cleanup failed.")


def _inflight_stale_seconds(settings: Settings) -> int:
    return max(300, settings.max_wall_time_seconds * 2)


def _utc_today_str(now: datetime | None = None) -> str:
    return (now or datetime.now(UTC)).strftime("%Y-%m-%d")


def _ensure_usage_row(
    db: Session,
    *,
    usage_date: str,
    scope_key: str,
    now: datetime,
) -> None:
    existing = db.get(LlmUsageDaily, (usage_date, scope_key))
    if existing is not None:
        return
    try:
        with db.begin_nested():
            db.add(
                LlmUsageDaily(
                    usage_date=usage_date,
                    scope_key=scope_key,
                    call_count=0,
                    updated_at=now,
                )
            )
            db.flush()
    except IntegrityError:
        pass


def check_llm_daily_quota_available(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    now: datetime | None = None,
) -> tuple[str, str] | None:
    """Read-only check whether global and per-project daily LLM quotas still have room."""
    today = _utc_today_str(now)
    global_row = db.get(LlmUsageDaily, (today, _GLOBAL_SCOPE_KEY))
    if global_row is not None and global_row.call_count >= settings.contest_llm_daily_limit_global:
        return (
            "GLOBAL_LLM_DAILY_LIMIT_EXCEEDED",
            f"전역 일일 LLM 호출 상한({settings.contest_llm_daily_limit_global}회)에 도달했습니다.",
        )
    proj_row = db.get(LlmUsageDaily, (today, project_id))
    if proj_row is not None and proj_row.call_count >= settings.contest_llm_daily_limit_per_project:
        return (
            "PROJECT_LLM_DAILY_LIMIT_EXCEEDED",
            f"프로젝트 일일 LLM 호출 상한({settings.contest_llm_daily_limit_per_project}회)에 "
            "도달했습니다.",
        )
    return None


def consume_llm_daily_quota(
    session_factory: sessionmaker[Session],
    settings: Settings,
    *,
    project_id: str,
    now: datetime | None = None,
) -> tuple[str, str] | None:
    """Atomically reserve 1 LLM call in DB (UTC date) right before an extraction call.

    Rolls back the global increment if the per-project limit is exhausted.
    """
    current = now or datetime.now(UTC)
    today = _utc_today_str(current)
    with _QUOTA_LOCK:
        with session_factory() as db:
            _ensure_usage_row(db, usage_date=today, scope_key=_GLOBAL_SCOPE_KEY, now=current)
            _ensure_usage_row(db, usage_date=today, scope_key=project_id, now=current)
            db.commit()

            global_res = db.execute(
                update(LlmUsageDaily)
                .where(
                    LlmUsageDaily.usage_date == today,
                    LlmUsageDaily.scope_key == _GLOBAL_SCOPE_KEY,
                    LlmUsageDaily.call_count < settings.contest_llm_daily_limit_global,
                )
                .values(call_count=LlmUsageDaily.call_count + 1, updated_at=current)
            )
            if global_res.rowcount == 0:
                db.rollback()
                return (
                    "GLOBAL_LLM_DAILY_LIMIT_EXCEEDED",
                    f"전역 일일 LLM 호출 상한({settings.contest_llm_daily_limit_global}회)에 "
                    "도달했습니다.",
                )

            proj_res = db.execute(
                update(LlmUsageDaily)
                .where(
                    LlmUsageDaily.usage_date == today,
                    LlmUsageDaily.scope_key == project_id,
                    LlmUsageDaily.call_count < settings.contest_llm_daily_limit_per_project,
                )
                .values(call_count=LlmUsageDaily.call_count + 1, updated_at=current)
            )
            if proj_res.rowcount == 0:
                db.rollback()
                return (
                    "PROJECT_LLM_DAILY_LIMIT_EXCEEDED",
                    f"프로젝트 일일 LLM 호출 상한"
                    f"({settings.contest_llm_daily_limit_per_project}회)에 도달했습니다.",
                )

            db.commit()
    return None


def _mark_if_stale(
    db: Session,
    job: InvestigationJob,
    *,
    now: datetime,
    stale_cutoff: datetime,
) -> bool:
    if job.status not in ("PENDING", "RUNNING"):
        return False
    last_seen = job.updated_at or job.created_at
    if last_seen.tzinfo is None:
        last_seen = last_seen.replace(tzinfo=UTC)
    if last_seen >= stale_cutoff:
        return False
    job.status = "FAILED"
    job.error_code = "INTERRUPTED_OR_STALE"
    job.error_message = (
        "서버 재시작 또는 제한 시간 초과로 조사 작업이 중단되었습니다. "
        "start_log_investigation으로 다시 실행해 주세요."
    )
    job.updated_at = now
    return True


def process_investigation_job(
    session_factory: sessionmaker[Session],
    settings: Settings,
    *,
    job_id: str,
    llm_client_override: LLMClient | None = None,
    gemini_transport: httpx.BaseTransport | None = None,
) -> None:
    """Run windowed LLM investigation for a private log project and persist outcomes."""
    with session_factory() as db:
        job = db.get(InvestigationJob, job_id)
        # Only a PENDING job may start. A queued job already marked INTERRUPTED_OR_STALE
        # (FAILED) must not run later: the user may have started a new job by then, and
        # running both would duplicate events and spend quota twice.
        if job is None or job.status != "PENDING":
            return
        proj = db.get(Project, job.project_id)
        if proj is None or proj.visibility != "private":
            job.status = "FAILED"
            job.error_code = "PROJECT_NOT_FOUND"
            job.error_message = "대상 비공개 프로젝트를 찾을 수 없습니다."
            job.updated_at = datetime.now(UTC)
            db.commit()
            return

        claimed = db.execute(
            update(InvestigationJob)
            .where(InvestigationJob.id == job_id, InvestigationJob.status == "PENDING")
            .values(status="RUNNING", updated_at=datetime.now(UTC))
        ).rowcount
        db.commit()
        if claimed == 0:
            return
        db.refresh(job)

        try:
            windows = build_unanalyzed_locator_windows(db, project_id=proj.id)

            budget = ExecutionBudget(
                max_iterations=max(
                    settings.max_iterations,
                    settings.contest_llm_max_extraction_calls_per_run + 2,
                ),
                max_tool_calls=settings.max_tool_calls,
                max_wall_time_seconds=settings.max_wall_time_seconds,
                max_tool_retries=settings.max_tool_retries,
            )
            run_id = f"run-{uuid.uuid4().hex[:10]}"
            run_row = AgentRun(
                id=run_id,
                project_id=proj.id,
                mode="investigation",
                goal=job.goal,
                baseline_commit=proj.baseline_commit,
                state="queued",
                budget=budget.model_dump(mode="json"),
                counters={"iterations": 0, "tool_calls": 0, "tokens_used": 0},
                model_version=(
                    settings.gemini_model if settings.llm_provider == "gemini_free" else "mock-1"
                ),
                prompt_version="extract_events.v1",
            )
            db.add(run_row)
            job.run_id = run_id
            db.commit()

            file_sink = JsonlTraceSink(base_dir=settings.log_dir)
            base_sink = CompositeTraceSink(db, file_sink=file_sink)

            class _CommittingTraceSink:
                def emit(self, event: Any) -> None:
                    base_sink.emit(event)
                    db.commit()

            sink = _CommittingTraceSink()
            registry = build_default_p0_registry(trace_sink=sink)
            ctx = ToolScopeContext(
                project_id=proj.id,
                baseline_commit=proj.baseline_commit,
                allowed_scope=proj.allowed_scope,
                repo_root=None,
            )
            llm_ctx = LLMProjectContext(
                is_real_project_data=True,
                external_transfer_consent=(
                    proj.external_transfer_consent_at is not None
                    and proj.consent_scope == "contest_private_log"
                ),
                redaction_file=settings.redaction_file,
            )
            llm_client = build_llm_client(
                settings,
                llm_ctx,
                inner_override=llm_client_override,
                gemini_transport=gemini_transport,
            )

            def _before_call() -> str | None:
                # Heartbeat: a long multi-window run must not look stale to status queries.
                job.updated_at = datetime.now(UTC)
                db.commit()
                quota_err = consume_llm_daily_quota(
                    session_factory, settings, project_id=proj.id
                )
                return quota_err[1] if quota_err is not None else None

            result = run_investigation(
                ctx=ctx,
                llm_client=llm_client,
                registry=registry,
                trace_sink=sink,
                masked_log_excerpt=windows[0].excerpt if windows else "",
                run_id=run_id,
                budget=budget,
                excerpt_windows=windows,
                max_extraction_calls=settings.contest_llm_max_extraction_calls_per_run,
                before_extraction_call=_before_call,
            )

            run_row.state = result.state
            run_row.counters = {
                "iterations": result.iterations_used,
                "tool_calls": result.tool_calls_used,
                "tokens_used": 0,
            }
            run_row.termination_reason = result.termination_reason

            if result.state == "failed":
                job.status = "FAILED"
                job.error_code = "EXTRACTION_FAILED"
                job.error_message = "모든 로그 창의 이벤트 추출에 실패했습니다."
                job.summary = {
                    "event_count": 0,
                    "events_with_verified_evidence": 0,
                    "decision_count": 0,
                    "claim_id": None,
                    "verification_status": "UNDETERMINED",
                    "total_windows": result.total_windows,
                    "analyzed_windows": result.analyzed_windows,
                    "failed_windows": result.failed_windows,
                    "skipped_windows": result.skipped_windows,
                    "skipped_messages": result.skipped_messages,
                    "skipped_reason": result.skipped_reason,
                    "analysis_status_label": result.analysis_status_label,
                }
            else:
                repo_root, allowed_scope = resolve_private_project_repo_context(db, settings, proj)
                outcome = persist_investigation_outcome(
                    db,
                    project_id=proj.id,
                    baseline_commit=proj.baseline_commit,
                    goal=job.goal,
                    result=result,
                    repo_root=repo_root,
                    allowed_scope=allowed_scope,
                )
                db.flush()
                ev_counts = count_project_evidence_analysis(db, proj.id)
                job.status = "COMPLETED"
                job.summary = {
                    "event_count": outcome["event_count"],
                    "events_with_verified_evidence": outcome["events_with_verified_evidence"],
                    "decision_count": outcome["decision_count"],
                    "claim_id": outcome["claim_id"],
                    "verification_status": (
                        result.verification.verification_status
                        if result.verification is not None
                        else "UNDETERMINED"
                    ),
                    "total_windows": result.total_windows,
                    "analyzed_windows": result.analyzed_windows,
                    "failed_windows": result.failed_windows,
                    "skipped_windows": result.skipped_windows,
                    "skipped_messages": result.skipped_messages,
                    "skipped_reason": result.skipped_reason,
                    "analysis_status_label": result.analysis_status_label,
                    **ev_counts,
                }
            job.updated_at = datetime.now(UTC)
            db.commit()
        except ContestProfileLLMDisabledError:
            db.rollback()
            _fail_job(
                db,
                job_id,
                error_code="LLM_INVESTIGATION_DISABLED",
                error_message="서버 LLM 조사 기능이 비활성화되어 있습니다.",
            )
        except SensitiveDataBlockedError:
            db.rollback()
            _fail_job(
                db,
                job_id,
                error_code="OUTBOUND_BLOCKED",
                error_message="외부 전송 보안 정책(llm_guard)에 의해 차단되었습니다.",
            )
        except Exception:  # noqa: BLE001 - never expose secrets or log fragments
            db.rollback()
            _logger.warning("Contest investigation job failed unexpectedly: job_id=%s", job_id)
            _fail_job(
                db,
                job_id,
                error_code="INTERNAL_ERROR",
                error_message="조사 처리 중 내부 오류가 발생했습니다. 다시 시도해 주세요.",
            )


def _fail_job(db: Session, job_id: str, *, error_code: str, error_message: str) -> None:
    job = db.get(InvestigationJob, job_id)
    if job is None:
        return
    job.status = "FAILED"
    job.error_code = error_code
    job.error_message = error_message
    job.updated_at = datetime.now(UTC)
    db.commit()


def start_log_investigation_service(
    session_factory: sessionmaker[Session],
    settings: Settings,
    *,
    project_id: str,
    project_token: str,
    goal: str = _DEFAULT_GOAL,
    run_async: bool = True,
    llm_client_override: LLMClient | None = None,
    gemini_transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Validate token, consent, feature switch, quota, and concurrency; enqueue job."""
    now = datetime.now(UTC)
    stale_cutoff = now - timedelta(seconds=_inflight_stale_seconds(settings))
    clean_goal = mask_sensitive_text((goal or "").strip())[:300] or _DEFAULT_GOAL

    with _START_LOCK:
        with session_factory() as db:
            _safe_cleanup_expired(db, settings)

            proj = resolve_accessible_project(db, project_id, project_token)
            if proj is None:
                return {
                    "accepted": False,
                    "error": "PROJECT_NOT_FOUND",
                    "message": "해당 프로젝트를 찾을 수 없습니다.",
                }
            if proj.visibility != "private":
                return {
                    "accepted": False,
                    "error": "PRIVATE_PROJECT_ONLY",
                    "message": "비공개 로그 프로젝트만 서버 LLM 조사를 실행할 수 있습니다.",
                }
            if (
                proj.external_transfer_consent_at is None
                or proj.consent_scope != "contest_private_log"
            ):
                return {
                    "accepted": False,
                    "error": "CONSENT_REQUIRED",
                    "message": (
                        "외부 모델 전송 동의가 기록된 비공개 프로젝트만 조사를 실행할 수 있습니다."
                    ),
                }
            if not settings.contest_llm_enabled:
                return {
                    "accepted": False,
                    "error": "LLM_INVESTIGATION_DISABLED",
                    "message": "서버 LLM 조사 기능 비활성 상태입니다.",
                }
            if settings.profile == "contest" and (
                settings.llm_provider != "gemini_free" or not settings.llm_api_key.strip()
            ):
                return {
                    "accepted": False,
                    "error": "LLM_INVESTIGATION_DISABLED",
                    "message": "서버 LLM 설정이 완료되지 않아 조사를 실행할 수 없습니다.",
                }

            ev_count = (
                db.scalar(
                    select(func.count())
                    .select_from(Evidence)
                    .where(Evidence.project_id == project_id)
                )
                or 0
            )
            if ev_count == 0:
                return {
                    "accepted": False,
                    "error": "NO_LOG_EVIDENCE",
                    "message": (
                        "분석할 대화 로그 근거가 없습니다. "
                        "먼저 submit_session_log로 로그를 제출하세요."
                    ),
                }

            ev_counts = count_project_evidence_analysis(db, project_id)
            unanalyzed_windows = build_unanalyzed_locator_windows(db, project_id=project_id)
            if not unanalyzed_windows:
                return cap_tool_response(
                    {
                        "accepted": False,
                        "error": "NOTHING_TO_ANALYZE",
                        "message": (
                            "모든 제출 로그가 이미 분석되었습니다. "
                            "새 로그를 제출한 뒤 다시 조사하세요."
                        ),
                        **ev_counts,
                    },
                    max_chars=settings.mcp_max_response_chars,
                )

            quota_err = check_llm_daily_quota_available(
                db, settings, project_id=project_id, now=now
            )
            if quota_err is not None:
                return {
                    "accepted": False,
                    "error": quota_err[0],
                    "message": quota_err[1],
                }

            inflight = db.scalars(
                select(InvestigationJob)
                .where(
                    InvestigationJob.project_id == project_id,
                    InvestigationJob.status.in_(("PENDING", "RUNNING")),
                )
                .order_by(InvestigationJob.created_at.desc())
            ).all()
            for existing in inflight:
                if _mark_if_stale(db, existing, now=now, stale_cutoff=stale_cutoff):
                    db.commit()
                    continue
                return cap_tool_response(
                    {
                        "accepted": False,
                        "error": "INVESTIGATION_IN_PROGRESS",
                        "job_id": existing.id,
                        "status": existing.status,
                        "status_label": _STATUS_LABELS.get(existing.status, existing.status),
                        "message": (
                            "이미 진행 중인 조사 작업이 있습니다. "
                            "get_investigation_status로 상태를 확인하세요."
                        ),
                    },
                    max_chars=settings.mcp_max_response_chars,
                )

            job_id = f"inv-{uuid.uuid4().hex[:12]}"
            db.add(
                InvestigationJob(
                    id=job_id,
                    project_id=project_id,
                    status="PENDING",
                    goal=clean_goal,
                    created_at=now,
                    updated_at=now,
                )
            )
            db.commit()

    if run_async:
        _EXECUTOR.submit(
            process_investigation_job,
            session_factory,
            settings,
            job_id=job_id,
            llm_client_override=llm_client_override,
            gemini_transport=gemini_transport,
        )
        final_status = "PENDING"
    else:
        process_investigation_job(
            session_factory,
            settings,
            job_id=job_id,
            llm_client_override=llm_client_override,
            gemini_transport=gemini_transport,
        )
        with session_factory() as db:
            done_job = db.get(InvestigationJob, job_id)
            final_status = done_job.status if done_job is not None else "FAILED"

    return cap_tool_response(
        {
            "accepted": True,
            "job_id": job_id,
            "project_id": project_id,
            "status": final_status,
            "status_label": _STATUS_LABELS.get(final_status, final_status),
        },
        max_chars=settings.mcp_max_response_chars,
    )


def get_investigation_status_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    project_token: str,
    job_id: str,
) -> dict[str, Any]:
    """Return DB-persisted status and windowed analysis summary for a private project job."""
    _safe_cleanup_expired(db, settings)

    proj = resolve_accessible_project(db, project_id, project_token)
    if proj is None:
        return {"error": "PROJECT_NOT_FOUND", "message": "해당 프로젝트를 찾을 수 없습니다."}
    if proj.visibility != "private":
        return {
            "error": "PRIVATE_PROJECT_ONLY",
            "message": "비공개 로그 프로젝트만 조사 상태를 조회할 수 있습니다.",
        }

    job = db.get(InvestigationJob, job_id)
    if job is None or job.project_id != project_id:
        return {
            "error": "JOB_NOT_FOUND",
            "message": (
                "해당 조사 작업을 찾을 수 없습니다. "
                "서버 재시작으로 기록이 사라졌거나 다른 프로젝트의 작업입니다."
            ),
        }

    now = datetime.now(UTC)
    stale_cutoff = now - timedelta(seconds=_inflight_stale_seconds(settings))
    if _mark_if_stale(db, job, now=now, stale_cutoff=stale_cutoff):
        db.commit()

    payload: dict[str, Any] = {
        "job_id": job.id,
        "project_id": job.project_id,
        "run_id": job.run_id,
        "status": job.status,
        "status_label": _STATUS_LABELS.get(job.status, job.status),
        "error_code": job.error_code,
        "error_message": job.error_message,
        "summary": job.summary,
        "created_at": job.created_at.isoformat(),
        "updated_at": job.updated_at.isoformat(),
    }
    return cap_tool_response(payload, max_chars=settings.mcp_max_response_chars)
