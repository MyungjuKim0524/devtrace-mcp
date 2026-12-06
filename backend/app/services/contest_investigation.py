"""Async server-side LLM investigation for contest private log projects (TC-24 / ADR-020)."""

from __future__ import annotations

import logging
import threading
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.agent.harness import ExecutionBudget
from app.agent.investigation_loop import run_investigation
from app.core.config import Settings
from app.db.models import (
    AgentRun,
    ExtractionWindow,
    InvestigationJob,
    LlmUsageDaily,
    Project,
    ToolTrace,
)
from app.domain.capabilities import project_has_verified_log
from app.domain.consent import can_send_to_third_party_llm, resolve_project_consent
from app.interfaces.llm import LLMClient
from app.security.masking import mask_sensitive_text
from app.services.contest_mcp_tools import resolve_accessible_project
from app.services.contest_private_logs import cleanup_expired_private_projects
from app.services.llm_factory import (
    ContestProfileLLMDisabledError,
    LLMProjectContext,
    build_llm_client,
)
from app.services.llm_guard import SensitiveDataBlockedError, prepare_outbound_excerpt
from app.services.repo_context import resolve_crosscheck_repo_context
from app.services.run_persistence import (
    build_unanalyzed_locator_windows,
    count_project_evidence_analysis,
    persist_investigation_outcome,
    run_state_after_persist,
)
from app.tools.contest_mcp_common import (
    cap_tool_response,
    paginate_items,
    response_text_length,
)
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
            consent = resolve_project_consent(proj)
            llm_ctx = LLMProjectContext(
                is_real_project_data=True,
                external_transfer_consent=can_send_to_third_party_llm(settings, consent),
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
                repo_root, allowed_scope = resolve_crosscheck_repo_context(db, settings, proj)
                outcome = persist_investigation_outcome(
                    db,
                    project_id=proj.id,
                    baseline_commit=proj.baseline_commit,
                    goal=job.goal,
                    result=result,
                    repo_root=repo_root,
                    allowed_scope=allowed_scope,
                    summary_max_chars=settings.builder_event_summary_max_chars,
                    crosscheck_commit_range=settings.crosscheck_commit_range,
                )
                run_row.counters = {
                    **run_row.counters,
                    "rejected_event_count": outcome["rejected_event_count"],
                    "rejected_reasons": outcome["rejected_reasons"],
                }
                run_row.state, run_row.termination_reason = run_state_after_persist(
                    run_row.state, run_row.termination_reason, outcome["verification_status"]
                )
                db.flush()
                ev_counts = count_project_evidence_analysis(db, proj.id)
                job.status = "COMPLETED"
                job.summary = {
                    "event_count": outcome["event_count"],
                    "events_with_verified_evidence": outcome["events_with_verified_evidence"],
                    "decision_count": outcome["decision_count"],
                    "claim_id": outcome["claim_id"],
                    "verification_status": outcome["verification_status"] or "UNDETERMINED",
                    "rejected_event_count": outcome["rejected_event_count"],
                    "rejected_reasons": outcome["rejected_reasons"],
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
        except Exception as exc:  # noqa: BLE001 - never expose secrets or log fragments
            db.rollback()
            _logger.warning(
                "Contest investigation job failed unexpectedly (%s): job_id=%s",
                type(exc).__name__,
                job_id,
            )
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


BUILDER_FLOW_STEPS: tuple[str, ...] = (
    "get_log_window(project_id, project_token)로 분석 창을 받습니다.",
    "submit_extracted_events(project_id, project_token, window_id, events)로 창의 사건을 "
    "제출합니다(창이 남아 있으면 반복).",
    'start_log_investigation(project_id, project_token, mode="finalize_builder_extraction")'
    "로 최종 판정합니다.",
)


def _llm_disabled_response(reason: str) -> dict[str, Any]:
    """TC-57 (1): server LLM off -> point the caller to the builder extraction flow (ADR-022).

    The tool's default mode stays "server_llm" (contract unchanged); only guidance is added.
    """
    return {
        "accepted": False,
        "error": "LLM_INVESTIGATION_DISABLED",
        "message": (
            f'{reason} 빌더 추출 경로에서는 mode="finalize_builder_extraction"을 사용하세요: '
            "get_log_window → submit_extracted_events → "
            'start_log_investigation(mode="finalize_builder_extraction").'
        ),
        "recommended_mode": "finalize_builder_extraction",
        "next_steps": list(BUILDER_FLOW_STEPS),
    }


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
            consent = resolve_project_consent(proj)
            if not consent.allows_third_party_llm:
                return {
                    "accepted": False,
                    "error": "CONSENT_REQUIRED",
                    "message": (
                        "외부 모델 전송 동의(consent_to_third_party_llm)가 기록된 "
                        "비공개 프로젝트만 서버 LLM 조사를 실행할 수 있습니다."
                    ),
                }
            if not settings.contest_llm_enabled:
                return _llm_disabled_response("서버 LLM 조사 기능 비활성 상태입니다.")
            if settings.profile == "contest" and (
                settings.llm_provider != "gemini_free" or not settings.llm_api_key.strip()
            ):
                return _llm_disabled_response(
                    "서버 LLM 설정이 완료되지 않아 조사를 실행할 수 없습니다."
                )

            if not project_has_verified_log(db, project_id):
                return {
                    "accepted": False,
                    "error": "LOG_REQUIRED",
                    "message": (
                        "역할 분석을 실행하려면 검증된 대화 로그가 필요합니다. "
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

            try:
                for win in unanalyzed_windows:
                    prepare_outbound_excerpt(
                        win.excerpt,
                        is_real_project_data=True,
                        external_transfer_consent=consent.allows_third_party_llm,
                        redaction_file=settings.redaction_file,
                    )
            except SensitiveDataBlockedError:
                return {
                    "accepted": False,
                    "error": "OUTBOUND_BLOCKED",
                    "message": "외부 전송 보안 정책(llm_guard)에 의해 차단되었습니다.",
                }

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


def build_investigation_trace_envelope(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    run_id: str | None,
    job_status: str,
    job_summary: dict[str, Any] | None = None,
    trace_cursor: str | None = None,
    trace_limit: int | None = None,
) -> dict[str, Any]:
    """Build sanitized, paginated execution trace and builder extraction summary (TC-36)."""
    run: AgentRun | None = None
    trace_rows: list[ToolTrace] = []
    if run_id:
        run = db.scalar(
            select(AgentRun).where(AgentRun.id == run_id, AgentRun.project_id == project_id)
        )
        if run is not None:
            trace_rows = db.scalars(
                select(ToolTrace)
                .where(ToolTrace.run_id == run.id, ToolTrace.project_id == project_id)
                .order_by(ToolTrace.created_at.asc(), ToolTrace.attempt.asc(), ToolTrace.id.asc())
            ).all()

    run_counters = dict(run.counters or {}) if run is not None else {}
    run_budget = dict(run.budget or {}) if run is not None else {}

    items: list[dict[str, Any]] = []
    # Tool-call error codes (ToolTrace) and event rejection reasons (validation) are different
    # things: keep them in separate counters so a tool timeout is never shown as a rejection.
    tool_error_counts: Counter[str] = Counter()
    rejection_counts: Counter[str] = Counter()
    for row in trace_rows:
        err_code = mask_sensitive_text(row.error_code) if row.error_code else None
        if err_code:
            tool_error_counts[err_code] += 1
        usage = row.usage if isinstance(row.usage, dict) else {}
        items.append(
            {
                "step": mask_sensitive_text(row.step),
                "tool_name": mask_sensitive_text(row.tool_name) if row.tool_name else None,
                "result_status": row.result_status,
                "error_code": err_code,
                "created_at": row.created_at.isoformat(),
                "budget_snapshot": {
                    "iterations": int(usage.get("iterations", run_counters.get("iterations", 0))),
                    "tool_calls": int(usage.get("tool_calls", run_counters.get("tool_calls", 0))),
                    "max_iterations": int(run_budget.get("max_iterations", 0)),
                    "max_tool_calls": int(run_budget.get("max_tool_calls", 0)),
                },
            }
        )

    windows = db.scalars(
        select(ExtractionWindow)
        .where(ExtractionWindow.project_id == project_id)
        .order_by(ExtractionWindow.issued_at.asc(), ExtractionWindow.id.asc())
    ).all()
    if isinstance(job_summary, dict) and isinstance(job_summary.get("rejected_reasons"), dict):
        for code, cnt in job_summary["rejected_reasons"].items():
            if isinstance(cnt, int) and cnt > 0:
                rejection_counts[mask_sensitive_text(str(code))] += cnt

    page = paginate_items(
        items,
        cursor=trace_cursor,
        limit=trace_limit,
        default_limit=settings.mcp_default_page_size,
        max_limit=settings.mcp_max_page_size,
    )
    return {
        "items": page["items"],
        "has_more": page["has_more"],
        "next_cursor": page["next_cursor"],
        "total_count": page["total_count"],
        "builder_extraction": {
            "windows_issued": len(windows),
            "windows_submitted": sum(1 for w in windows if w.status == "SUBMITTED"),
            "windows_submitted_empty": sum(1 for w in windows if w.status == "SUBMITTED_EMPTY"),
            "windows_exhausted": sum(1 for w in windows if w.status == "EXHAUSTED"),
            "rejected_total": sum(w.rejected_count for w in windows),
            "windows_unsubmitted": sum(
                1 for w in windows if w.status not in {"SUBMITTED", "SUBMITTED_EMPTY"}
            ),
            "window_attempts": [
                {
                    "window_id": w.id,
                    "status": w.status,
                    "attempts": w.attempts,
                    "rejected_count": w.rejected_count,
                }
                for w in windows
            ],
            "rejection_reason_counts": dict(sorted(rejection_counts.items())),
            "rejection_reason_counts_scope": (
                "서버 사건 검증에서 거절된 사유 코드별 건수(작업 요약 기준). "
                "빌더 제출 거절은 창별 rejected_count로만 집계되며 사유 코드는 "
                "submit_extracted_events 응답에서 확인합니다."
            ),
            "tool_error_counts": dict(sorted(tool_error_counts.items())),
            "termination_reason": run.termination_reason if run is not None else None,
            "analysis_status": job_status,
            "analysis_status_label": _STATUS_LABELS.get(job_status, job_status),
        },
    }


def get_investigation_status_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    project_token: str,
    job_id: str,
    include_trace: bool = False,
    trace_cursor: str | None = None,
    trace_limit: int | None = None,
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
    if include_trace:
        limit = trace_limit
        while True:
            try:
                payload["trace"] = build_investigation_trace_envelope(
                    db,
                    settings,
                    project_id=job.project_id,
                    run_id=job.run_id,
                    job_status=job.status,
                    job_summary=job.summary if isinstance(job.summary, dict) else None,
                    trace_cursor=trace_cursor,
                    trace_limit=limit,
                )
            except ValueError as exc:
                return {"error": "INVALID_CURSOR", "message": str(exc)}
            # The trace page is nested, so cap_tool_response cannot fix its cursor. Shrink the
            # page instead of letting the cap halve it (which would skip items between pages).
            kept = len(payload["trace"]["items"])
            if kept <= 1 or response_text_length(payload) <= settings.mcp_max_response_chars:
                break
            limit = max(1, kept // 2)
    return cap_tool_response(payload, max_chars=settings.mcp_max_response_chars)
