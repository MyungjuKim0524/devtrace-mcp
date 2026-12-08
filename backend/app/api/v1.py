"""V1.0 HTTP API routes (T01-19, T01-20, G-01~G-11, G-16)."""

from __future__ import annotations

import hmac
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.agent.deterministic_plan import DeterministicPlan
from app.agent.harness import ExecutionBudget
from app.agent.investigation_loop import run_investigation
from app.core.config import Settings, get_settings
from app.db.models import (
    AgentRun,
    Claim,
    Evidence,
    PreviewTokenUse,
    Project,
    Source,
    ToolTrace,
)
from app.domain.capabilities import (
    compute_project_capabilities,
    fetch_verified_log_project_ids,
    project_has_verified_log,
)
from app.domain.consent import (
    build_profile_consent_policy,
    is_third_party_llm_active,
    normalize_consent_inputs,
    resolve_project_consent,
)
from app.domain.source_kinds import CONVERSATION_LOG_KINDS, SOURCE_KIND_CLAUDE_CODE_JSONL
from app.repositories.project_repo import ProjectRepository
from app.security.masking import (
    mask_sensitive_text,
    sanitize_repository_ref_for_display,
    scan_sensitive_findings,
)
from app.services.contest_private_logs import (
    apply_inline_redaction,
    issue_local_preview_token,
    verify_local_preview_token,
)
from app.services.learning_service import (
    AnswerTooLargeError,
    BaselineMismatchError,
    IdempotencyConflictError,
    InsufficientGroundingError,
    LearningLLMFailureError,
    LearningNotFoundError,
    LearningValidationError,
    QuestionNotClosedError,
    QuestionNotCurrentError,
    SessionClosedError,
    create_learning_session_service,
    delete_learning_session_service,
    get_learning_session_service,
    get_record_answer_service,
    submit_learning_answer_service,
)
from app.services.llm_factory import LLMProjectContext, build_llm_client
from app.services.llm_guard import SensitiveDataBlockedError, prepare_outbound_excerpt
from app.services.log_parser import (
    LogParseError,
    normalize_speaker_role,
    parse_claude_code_jsonl,
    stored_excerpt_source_text,
)
from app.services.remote_bridge import (
    RemoteBridgeError,
    confirm_remote_session_logs,
    create_remote_private_project,
    get_remote_project_status,
    import_remote_private_project,
    preview_remote_session_logs,
)
from app.services.repo_context import resolve_crosscheck_repo_context
from app.services.repo_registration import RepoRegistrationError, validate_repo_registration
from app.services.report_service import build_project_report
from app.services.review_service import ReviewResumeError, submit_review_and_resume
from app.services.run_persistence import (
    build_unanalyzed_locator_windows,
    count_project_evidence_analysis,
    persist_investigation_outcome,
    run_state_after_persist,
)
from app.tools.mcp_adapter import build_default_p0_registry
from app.tools.scope_guard import ToolScopeContext
from app.trace.db_sink import CompositeTraceSink
from app.trace.jsonl_sink import JsonlTraceSink

router = APIRouter(prefix="/api/v1")


def get_db_session(request: Request) -> Session:
    """Yield a SQLAlchemy session from app.state.session_factory."""
    factory = request.app.state.session_factory
    with factory() as session:
        yield session


class CreateProjectBody(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    source_type: Literal["local_path", "archive", "remote_url"] = "local_path"
    repository_ref: str = Field(min_length=1, max_length=500)
    baseline_commit: str = Field(min_length=4, max_length=64)
    allowed_scope: list[str] = Field(min_length=1)
    external_transfer_consent: bool = False
    consent_to_store_masked_excerpts: bool | None = None
    consent_to_builder_processing: bool | None = None
    consent_to_third_party_llm: bool | None = None


class PreviewSourceBody(BaseModel):
    external_id: str = Field(default="preview.jsonl", min_length=1, max_length=255)
    raw_jsonl: str = Field(min_length=1)
    redact_terms: list[str] = Field(default_factory=list)


class CreateSourceBody(BaseModel):
    external_id: str = Field(min_length=1, max_length=255)
    raw_jsonl: str = Field(min_length=1)
    mode: Literal["confirm", "submit"] | None = None
    preview_token: str | None = None
    redact_terms: list[str] = Field(default_factory=list)


class RescanBody(BaseModel):
    excluded_ids: list[str] = Field(default_factory=list)


class CreateRunBody(BaseModel):
    mode: Literal["investigation"] = "investigation"
    goal: str = Field(min_length=1, max_length=500)
    scope: dict[str, str] | None = None


class ReviewBody(BaseModel):
    target_ref: str = Field(min_length=1, max_length=64)
    action: Literal["confirm", "defer"]
    statement: str = ""


def _api_error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status,
        detail={
            "code": code,
            "message": mask_sensitive_text(message),
            "request_id": uuid.uuid4().hex[:12],
        },
    )


@router.get("/profile")
def get_profile_policy(
    cfg: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    """Return profile-specific processing actor, form, retention, and capability rules."""
    return build_profile_consent_policy(cfg).model_dump(mode="json")


@router.get("/projects")
def list_projects(
    db: Annotated[Session, Depends(get_db_session)],
) -> list[dict[str, Any]]:
    rows = db.scalars(select(Project).order_by(Project.created_at.desc())).all()
    if not rows:
        return []

    project_ids = [p.id for p in rows]
    # One query that returns only the newest run per project (not every historical run row).
    ranked_runs = (
        select(
            AgentRun.project_id.label("project_id"),
            AgentRun.state.label("state"),
            func.row_number()
            .over(partition_by=AgentRun.project_id, order_by=AgentRun.created_at.desc())
            .label("rn"),
        )
        .where(AgentRun.project_id.in_(project_ids))
        .subquery()
    )
    latest_run_by_project: dict[str, str] = {
        pid: state
        for pid, state in db.execute(
            select(ranked_runs.c.project_id, ranked_runs.c.state).where(ranked_runs.c.rn == 1)
        ).all()
    }

    log_project_ids = fetch_verified_log_project_ids(db, project_ids)

    out: list[dict[str, Any]] = []
    for p in rows:
        capabilities, missing_inputs = compute_project_capabilities(
            p, has_verified_log=(p.id in log_project_ids)
        )
        consent_state = resolve_project_consent(p)
        out.append(
            {
                "project_id": p.id,
                "name": mask_sensitive_text(p.name),
                "source_type": p.source_type,
                "repository_ref": sanitize_repository_ref_for_display(
                    p.source_type, p.repository_ref
                ),
                "baseline_commit": p.baseline_commit,
                "allowed_scope": p.allowed_scope,
                "latest_run_state": latest_run_by_project.get(p.id),
                "visibility": p.visibility,
                "available_capabilities": capabilities,
                "missing_inputs": missing_inputs,
                "consent": consent_state.model_dump(mode="json"),
            }
        )
    return out


@router.post("/projects", status_code=201)
def create_project(
    body: CreateProjectBody,
    db: Annotated[Session, Depends(get_db_session)],
    cfg: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    project_id = uuid.uuid4().hex[:16]
    clone_dir = cfg.repos_dir / project_id if body.source_type == "remote_url" else None
    try:
        validated = validate_repo_registration(
            source_type=body.source_type,
            repository_ref=body.repository_ref,
            baseline_commit=body.baseline_commit,
            allowed_scope=body.allowed_scope,
            external_transfer_consent=body.external_transfer_consent,
            clone_target_dir=clone_dir,
            clone_timeout_seconds=cfg.clone_timeout_seconds,
            max_clone_size_mb=cfg.max_clone_size_mb,
            profile=cfg.profile,
        )
    except RepoRegistrationError as exc:
        raise _api_error(400, "INVALID_REGISTRATION", str(exc)) from exc

    now = datetime.now(UTC)
    consent = normalize_consent_inputs(
        consent_to_store_masked_excerpts=body.consent_to_store_masked_excerpts,
        consent_to_builder_processing=body.consent_to_builder_processing,
        consent_to_third_party_llm=body.consent_to_third_party_llm,
        legacy_external_transfer_consent=body.external_transfer_consent,
        legacy_scope="masked_minimal_excerpt",
        now=now,
    )
    proj = Project(
        id=project_id,
        name=body.name.strip(),
        source_type=validated.source_type,
        repository_ref=validated.repository_ref,
        baseline_commit=validated.baseline_commit,
        allowed_scope=validated.allowed_scope,
        external_transfer_consent_at=consent.third_party_llm.timestamp,
        consent_scope="masked_minimal_excerpt" if consent.allows_third_party_llm else None,
        consent_to_store_masked_excerpts=consent.store_masked_excerpts.value,
        consent_to_store_masked_excerpts_at=consent.store_masked_excerpts.timestamp,
        consent_to_builder_processing=consent.builder_processing.value,
        consent_to_builder_processing_at=consent.builder_processing.timestamp,
        consent_to_third_party_llm=consent.third_party_llm.value,
        consent_to_third_party_llm_at=consent.third_party_llm.timestamp,
    )
    db.add(proj)
    db.commit()
    capabilities, missing_inputs = compute_project_capabilities(proj, has_verified_log=False)
    return {
        "project_id": proj.id,
        "available_capabilities": capabilities,
        "missing_inputs": missing_inputs,
    }


@router.delete("/projects/{project_id}")
def delete_project(
    project_id: str,
    db: Annotated[Session, Depends(get_db_session)],
    cfg: Annotated[Settings, Depends(get_settings)],
    confirm_project_id: Annotated[str | None, Header(alias="X-Confirm-Project-Id")] = None,
) -> dict[str, bool]:
    if not confirm_project_id or not hmac.compare_digest(confirm_project_id, project_id):
        raise _api_error(
            412,
            "DELETE_CONFIRMATION_REQUIRED",
            "삭제 확인 헤더(X-Confirm-Project-Id)가 일치하지 않습니다.",
        )
    repo = ProjectRepository(db)
    deleted = repo.delete_project(project_id, log_dir=cfg.log_dir, repos_dir=cfg.repos_dir)
    if not deleted:
        raise _api_error(404, "PROJECT_NOT_FOUND", "프로젝트를 찾을 수 없습니다.")
    return {"deleted": True}


@router.get("/projects/{project_id}/sources")
def list_sources(
    project_id: str, db: Annotated[Session, Depends(get_db_session)]
) -> list[dict[str, str]]:
    if db.get(Project, project_id) is None:
        raise _api_error(404, "PROJECT_NOT_FOUND", "프로젝트를 찾을 수 없습니다.")
    rows = db.scalars(select(Source).where(Source.project_id == project_id)).all()
    return [
        {
            "source_id": s.id,
            "kind": s.kind,
            "external_id": mask_sensitive_text(s.external_id),
            "validation_status": s.validation_status,
        }
        for s in rows
    ]


@router.post("/projects/{project_id}/sources/preview")
def preview_source(
    project_id: str,
    body: PreviewSourceBody,
    db: Annotated[Session, Depends(get_db_session)],
    cfg: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    """Run parse->redact->mask preview with zero DB writes and zero LLM calls."""
    proj = db.get(Project, project_id)
    if proj is None:
        raise _api_error(404, "PROJECT_NOT_FOUND", "프로젝트를 찾을 수 없습니다.")
    max_bytes = cfg.max_log_file_mb * 1024 * 1024
    if len(body.raw_jsonl.encode("utf-8")) > max_bytes:
        raise _api_error(
            413,
            "LOG_TOO_LARGE",
            f"로그 파일은 최대 {cfg.max_log_file_mb}MB까지 업로드할 수 있습니다.",
        )
    try:
        parsed = parse_claude_code_jsonl(body.raw_jsonl)
    except LogParseError as exc:
        raise _api_error(422, "INVALID_LOG_FORMAT", str(exc)) from exc

    token_bundle, token_err = issue_local_preview_token(
        cfg,
        proj,
        content=body.raw_jsonl,
        log_format=SOURCE_KIND_CLAUDE_CODE_JSONL,
        redact_terms=body.redact_terms,
    )
    if token_err is not None or token_bundle is None:
        err = token_err or {"error": "LOG_PREVIEW_FAILED", "message": "미리보기에 실패했습니다."}
        raise _api_error(422, err["error"], err["message"])

    by_type: dict[str, int] = {}
    findings_total = 0
    masked_preview: list[dict[str, str]] = []
    used_chars = 0
    for msg in parsed.messages:
        redacted_text = (
            apply_inline_redaction(msg.text, body.redact_terms) if body.redact_terms else msg.text
        )
        for f in scan_sensitive_findings(redacted_text, locator=msg.locator):
            findings_total += 1
            by_type[f.pattern_type] = by_type.get(f.pattern_type, 0) + 1
        if len(masked_preview) < cfg.preview_max_messages:
            excerpt = mask_sensitive_text(
                stored_excerpt_source_text(redacted_text, msg.tool_names)
            )[:400]
            if not masked_preview or used_chars + len(excerpt) <= cfg.preview_max_chars:
                masked_preview.append(
                    {
                        "speaker_role": normalize_speaker_role(msg.role),
                        "locator": msg.locator,
                        "masked_excerpt": excerpt[: cfg.preview_max_chars],
                    }
                )
                used_chars += len(excerpt)

    return {
        "project_id": project_id,
        "external_id": mask_sensitive_text(body.external_id),
        "log_format": SOURCE_KIND_CLAUDE_CODE_JSONL,
        "masked_preview": masked_preview,
        "findings": {"total": findings_total, "by_type": by_type},
        "truncation": {
            "total_parsed_messages": len(parsed.messages),
            "preview_messages_shown": len(masked_preview),
            "preview_truncated": len(masked_preview) < len(parsed.messages),
        },
        "processing_disclosure": token_bundle["processing_disclosure"],
        "preview_token": token_bundle["preview_token"],
        "expires_in_seconds": token_bundle["expires_in_seconds"],
        "notice": token_bundle["notice"],
    }


@router.post("/projects/{project_id}/sources", status_code=201)
def create_source(
    project_id: str,
    body: CreateSourceBody,
    db: Annotated[Session, Depends(get_db_session)],
    cfg: Annotated[Settings, Depends(get_settings)],
) -> dict[str, str]:
    proj = db.get(Project, project_id)
    if proj is None:
        raise _api_error(404, "PROJECT_NOT_FOUND", "프로젝트를 찾을 수 없습니다.")
    if not resolve_project_consent(proj).allows_store_masked_excerpts:
        raise _api_error(
            422,
            "CONSENT_REQUIRED",
            "대화 로그를 저장하려면 마스킹 발췌 저장 동의"
            "(consent_to_store_masked_excerpts)가 필요합니다.",
        )
    token_use: PreviewTokenUse | None = None
    if body.mode == "confirm" or body.preview_token is not None:
        token_use, token_err = verify_local_preview_token(
            db,
            cfg,
            project_id=project_id,
            content=body.raw_jsonl,
            log_format=SOURCE_KIND_CLAUDE_CODE_JSONL,
            redact_terms=body.redact_terms,
            preview_token=body.preview_token,
        )
        if token_err is not None or token_use is None:
            err = token_err or {
                "error": "PREVIEW_REQUIRED",
                "message": "미리보기 확인이 필요합니다.",
            }
            raise _api_error(422, err["error"], err["message"])
    # T01-23 / ADR-017: enforce API_SPEC input limits server-side (frontend checks are UX only).
    max_bytes = cfg.max_log_file_mb * 1024 * 1024
    if len(body.raw_jsonl.encode("utf-8")) > max_bytes:
        raise _api_error(
            413,
            "LOG_TOO_LARGE",
            f"로그 파일은 최대 {cfg.max_log_file_mb}MB까지 업로드할 수 있습니다.",
        )
    source_count = db.scalar(
        select(func.count()).select_from(Source).where(Source.project_id == project_id)
    )
    if (source_count or 0) >= cfg.max_sources_per_project:
        raise _api_error(
            409,
            "SOURCE_LIMIT_EXCEEDED",
            f"프로젝트당 로그는 최대 {cfg.max_sources_per_project}개까지 등록할 수 있습니다.",
        )
    try:
        parsed = parse_claude_code_jsonl(body.raw_jsonl)
    except LogParseError as exc:
        raise _api_error(422, "INVALID_LOG_FORMAT", str(exc)) from exc

    findings: list[dict[str, Any]] = []
    for msg in parsed.messages:
        redacted_text = (
            apply_inline_redaction(msg.text, body.redact_terms) if body.redact_terms else msg.text
        )
        for f in scan_sensitive_findings(redacted_text, locator=msg.locator):
            findings.append(f.model_dump(mode="json"))

    if token_use is not None:
        db.execute(delete(PreviewTokenUse).where(PreviewTokenUse.expires_at < datetime.now(UTC)))
        db.add(token_use)

    source = Source(
        id=uuid.uuid4().hex[:16],
        project_id=project_id,
        kind=SOURCE_KIND_CLAUDE_CODE_JSONL,
        external_id=body.external_id,
        version=parsed.format_version,
        validation_status="warning" if findings else "passed",
        scan_findings_json=findings,
    )
    db.add(source)
    db.flush()

    next_seq = (
        db.scalar(
            select(func.coalesce(func.max(Evidence.seq), 0)).where(
                Evidence.project_id == project_id
            )
        )
        or 0
    )
    for offset, msg in enumerate(parsed.messages, start=1):
        redacted_text = (
            apply_inline_redaction(msg.text, body.redact_terms) if body.redact_terms else msg.text
        )
        db.add(
            Evidence(
                id=uuid.uuid4().hex[:16],
                project_id=project_id,
                source_id=source.id,
                locator=msg.locator,
                safe_excerpt=mask_sensitive_text(
                    stored_excerpt_source_text(redacted_text, msg.tool_names)
                )[:400],
                seq=next_seq + offset,
                speaker_role=normalize_speaker_role(msg.role),
                tool_names_json=list(msg.tool_names),
            )
        )
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise _api_error(
            422,
            "PREVIEW_TOKEN_REUSED",
            "이미 사용된 미리보기 토큰입니다. 다시 미리보기를 실행하세요.",
        ) from exc
    return {"source_id": source.id, "validation_status": source.validation_status}


@router.delete("/projects/{project_id}/sources/{source_id}")
def delete_source(
    project_id: str, source_id: str, db: Annotated[Session, Depends(get_db_session)]
) -> dict[str, bool]:
    src = ProjectRepository(db).get_source(project_id, source_id)
    if src is None:
        raise _api_error(404, "SOURCE_NOT_FOUND", "출처를 찾을 수 없습니다.")
    db.delete(src)
    db.commit()
    return {"deleted": True}


@router.get("/projects/{project_id}/sources/{source_id}/scan")
def get_source_scan(
    project_id: str, source_id: str, db: Annotated[Session, Depends(get_db_session)]
) -> list[dict[str, Any]]:
    src = ProjectRepository(db).get_source(project_id, source_id)
    if src is None:
        raise _api_error(404, "SOURCE_NOT_FOUND", "출처를 찾을 수 없습니다.")
    return src.scan_findings_json


@router.post("/projects/{project_id}/sources/{source_id}/rescan")
def rescan_source(
    project_id: str,
    source_id: str,
    body: RescanBody,
    db: Annotated[Session, Depends(get_db_session)],
) -> list[dict[str, Any]]:
    src = ProjectRepository(db).get_source(project_id, source_id)
    if src is None:
        raise _api_error(404, "SOURCE_NOT_FOUND", "출처를 찾을 수 없습니다.")
    excluded = set(body.excluded_ids)
    updated = [{**f, "excluded": f.get("finding_id") in excluded} for f in src.scan_findings_json]
    src.scan_findings_json = updated
    db.commit()
    return updated


@router.post("/projects/{project_id}/runs", status_code=202)
def create_run(
    project_id: str,
    body: CreateRunBody,
    db: Annotated[Session, Depends(get_db_session)],
    cfg: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    proj = db.get(Project, project_id)
    if proj is None:
        raise _api_error(404, "PROJECT_NOT_FOUND", "프로젝트를 찾을 수 없습니다.")
    if not project_has_verified_log(db, project_id):
        # P1: role attribution requires a verified conversation log; 0 job/LLM/quota side effects.
        raise _api_error(
            422,
            "LOG_REQUIRED",
            "역할 분석을 실행하려면 검증된 대화 로그가 필요합니다. "
            "저장소만 등록된 프로젝트는 구조 Q&A만 가능합니다.",
        )
    consent = resolve_project_consent(proj)
    if not consent.allows_third_party_llm:
        # Fail closed before any run row or LLM client exists (G-05, P1-7).
        raise _api_error(
            422, "OUTBOUND_BLOCKED", "외부 전송 동의가 기록되지 않은 프로젝트는 조사할 수 없습니다."
        )
    if cfg.llm_provider != "mock" and not is_third_party_llm_active(cfg):
        raise _api_error(
            422,
            "OUTBOUND_BLOCKED",
            "제3자 LLM 실행 조건(provider·API 키)이 충족되지 않았습니다.",
        )

    counts = count_project_evidence_analysis(db, project_id)
    windows = build_unanalyzed_locator_windows(db, project_id=project_id)
    if counts["total_messages"] > 0 and not windows:
        return {
            "run_id": None,
            "state": "nothing_to_analyze",
            "error": "NOTHING_TO_ANALYZE",
            "message": "미분석 근거가 없습니다. 새 로그를 제출한 뒤 다시 실행하세요.",
            **counts,
        }
    masked_excerpt = windows[0].excerpt if windows else body.goal
    try:
        for candidate in ([w.excerpt for w in windows] if windows else [masked_excerpt]):
            prepare_outbound_excerpt(
                candidate,
                is_real_project_data=True,
                external_transfer_consent=consent.allows_third_party_llm,
                redaction_file=cfg.redaction_file,
            )
    except SensitiveDataBlockedError as exc:
        raise _api_error(422, "OUTBOUND_BLOCKED", f"외부 전송 관문에서 차단됨: {exc}") from exc

    budget = ExecutionBudget(
        max_iterations=cfg.max_iterations,
        max_tool_calls=cfg.max_tool_calls,
        max_wall_time_seconds=cfg.max_wall_time_seconds,
        max_tool_retries=cfg.max_tool_retries,
    )
    run_id = f"run-{uuid.uuid4().hex[:10]}"
    run_row = AgentRun(
        id=run_id,
        project_id=proj.id,
        mode=body.mode,
        goal=body.goal,
        baseline_commit=proj.baseline_commit,
        state="queued",
        budget=budget.model_dump(mode="json"),
        counters={"iterations": 0, "tool_calls": 0, "tokens_used": 0},
        model_version=cfg.gemini_model if cfg.llm_provider == "gemini_free" else "mock-1",
        prompt_version="extract_events.v1",
    )
    db.add(run_row)
    db.flush()

    file_sink = JsonlTraceSink(base_dir=cfg.log_dir)
    sink = CompositeTraceSink(db, file_sink=file_sink)
    registry = build_default_p0_registry(trace_sink=sink)
    ctx = ToolScopeContext(
        project_id=proj.id,
        baseline_commit=proj.baseline_commit,
        allowed_scope=proj.allowed_scope,
        repo_root=Path(proj.repository_ref) if proj.source_type == "local_path" else None,
    )
    llm_ctx = LLMProjectContext(
        # Local projects hold user data: the outbound guard must enforce consent (G-05).
        is_real_project_data=True,
        external_transfer_consent=consent.allows_third_party_llm,
        redaction_file=cfg.redaction_file,
    )
    llm_client = build_llm_client(cfg, llm_ctx)
    # ADR-017 / T01-25: V1.0 uses a deterministic tool plan (AGENT_HARNESS).
    plan = DeterministicPlan(goal=body.goal, ctx=ctx)
    try:
        result = run_investigation(
            ctx=ctx,
            llm_client=llm_client,
            registry=registry,
            trace_sink=sink,
            masked_log_excerpt=masked_excerpt,
            run_id=run_id,
            budget=budget,
            planned_tool_calls=plan.initial_calls(),
            plan_followup=plan.followup,
            excerpt_windows=windows if windows else None,
            max_extraction_calls=1,
        )
    except SensitiveDataBlockedError as exc:
        # Fail closed, but report a clear error instead of an unhandled 500.
        # The uncommitted run row is rolled back when the session closes.
        raise _api_error(422, "OUTBOUND_BLOCKED", f"외부 전송 관문에서 차단됨: {exc}") from exc

    run_row.state = result.state
    run_row.counters = {
        "iterations": result.iterations_used,
        "tool_calls": result.tool_calls_used,
        "tokens_used": 0,
    }
    run_row.termination_reason = result.termination_reason

    # TC-05a/05b (ADR-018): events + verified evidence links, derived decisions and the
    # goal claim are persisted by the same function the demo seed builder uses.
    # TC-55: same shared event validation and TC-33 repo cross-check as the contest paths
    # (repo_root is None for a missing repository or an all-zero baseline -> log-only judgment).
    repo_root, allowed_scope = resolve_crosscheck_repo_context(db, cfg, proj)
    outcome = persist_investigation_outcome(
        db,
        project_id=proj.id,
        baseline_commit=proj.baseline_commit,
        goal=body.goal,
        result=result,
        repo_root=repo_root,
        allowed_scope=allowed_scope,
        summary_max_chars=cfg.builder_event_summary_max_chars,
        crosscheck_commit_range=cfg.crosscheck_commit_range,
    )
    run_row.counters = {
        **run_row.counters,
        "rejected_event_count": outcome["rejected_event_count"],
        "rejected_reasons": outcome["rejected_reasons"],
    }
    run_row.state, run_row.termination_reason = run_state_after_persist(
        run_row.state, run_row.termination_reason, outcome["verification_status"]
    )
    db.commit()

    return {
        "run_id": run_row.id,
        "state": run_row.state,
        "counters": run_row.counters,
        "termination_reason": run_row.termination_reason,
    }


@router.get("/projects/{project_id}/runs/{run_id}")
def get_run(
    project_id: str, run_id: str, db: Annotated[Session, Depends(get_db_session)]
) -> dict[str, Any]:
    run_row = db.scalar(
        select(AgentRun).where(AgentRun.project_id == project_id, AgentRun.id == run_id)
    )
    if run_row is None:
        raise _api_error(404, "RUN_NOT_FOUND", "실행을 찾을 수 없습니다.")
    return {
        "run_id": run_row.id,
        "state": run_row.state,
        "counters": run_row.counters,
        "termination_reason": run_row.termination_reason,
    }


@router.get("/projects/{project_id}/runs/{run_id}/events")
def get_run_events(
    project_id: str, run_id: str, db: Annotated[Session, Depends(get_db_session)]
) -> list[dict[str, Any]]:
    run_row = db.scalar(
        select(AgentRun).where(AgentRun.project_id == project_id, AgentRun.id == run_id)
    )
    if run_row is None:
        raise _api_error(404, "RUN_NOT_FOUND", "실행을 찾을 수 없습니다.")
    traces = db.scalars(
        select(ToolTrace)
        .where(ToolTrace.project_id == project_id, ToolTrace.run_id == run_id)
        .order_by(ToolTrace.created_at.asc())
    ).all()
    return [
        {
            "event_id": t.id,
            "step": t.step,
            "tool_name": t.tool_name or "-",
            "result_status": t.result_status,
            "latency_ms": t.latency_ms,
            "safe_summary": t.error_detail or t.step,
        }
        for t in traces
    ]


@router.post("/projects/{project_id}/runs/{run_id}/cancel")
def cancel_run(
    project_id: str, run_id: str, db: Annotated[Session, Depends(get_db_session)]
) -> dict[str, Any]:
    run_row = db.scalar(
        select(AgentRun).where(AgentRun.project_id == project_id, AgentRun.id == run_id)
    )
    if run_row is None:
        raise _api_error(404, "RUN_NOT_FOUND", "실행을 찾을 수 없습니다.")
    if run_row.state in {"queued", "running", "verifying", "awaiting_review"}:
        run_row.state = "partial"
        run_row.termination_reason = "user_cancelled"
        db.commit()
    return {
        "run_id": run_row.id,
        "state": run_row.state,
        "counters": run_row.counters,
        "termination_reason": run_row.termination_reason,
    }


@router.get("/projects/{project_id}/runs/{run_id}/review-items")
def get_review_items(
    project_id: str, run_id: str, db: Annotated[Session, Depends(get_db_session)]
) -> list[dict[str, str]]:
    run_row = db.scalar(
        select(AgentRun).where(AgentRun.project_id == project_id, AgentRun.id == run_id)
    )
    if run_row is None:
        raise _api_error(404, "RUN_NOT_FOUND", "실행을 찾을 수 없습니다.")
    claims = db.scalars(
        select(Claim).where(
            Claim.project_id == project_id, Claim.verification_status == "UNDETERMINED"
        )
    ).all()
    return [
        {
            "target_ref": c.id,
            "reason": c.uncertainty_reason or "근거 확인 필요",
            "review_status": "pending",
        }
        for c in claims
    ]


@router.post("/projects/{project_id}/runs/{run_id}/reviews")
def submit_review(
    project_id: str,
    run_id: str,
    body: ReviewBody,
    db: Annotated[Session, Depends(get_db_session)],
) -> dict[str, str]:
    run_row = db.scalar(
        select(AgentRun).where(AgentRun.project_id == project_id, AgentRun.id == run_id)
    )
    proj = db.get(Project, project_id)
    if run_row is None or proj is None:
        raise _api_error(404, "RUN_NOT_FOUND", "실행 또는 프로젝트를 찾을 수 없습니다.")
    try:
        res = submit_review_and_resume(
            db,
            project_id=project_id,
            run_project_id=run_row.project_id,
            run_baseline_commit=run_row.baseline_commit,
            expected_baseline_commit=proj.baseline_commit,
            current_state=run_row.state,  # type: ignore[arg-type]
            budget=ExecutionBudget.model_validate(run_row.budget),
            iterations_used=int(run_row.counters.get("iterations", 0)),
            tool_calls_used=int(run_row.counters.get("tool_calls", 0)),
            target_kind="claim",
            target_id=body.target_ref,
            action=body.action,
            user_statement=body.statement,
        )
    except ReviewResumeError as exc:
        raise _api_error(409, "REVIEW_CONFLICT", str(exc)) from exc
    run_row.state = res.run_state
    run_row.termination_reason = res.termination_reason
    db.commit()
    return {"review_id": res.review_id, "state": res.run_state}


@router.get("/projects/{project_id}/report")
def get_report(
    project_id: str, db: Annotated[Session, Depends(get_db_session)]
) -> dict[str, Any]:
    report = build_project_report(db, project_id)
    if report is None:
        raise _api_error(404, "PROJECT_NOT_FOUND", "프로젝트를 찾을 수 없습니다.")
    return report.model_dump(mode="json")


@router.get("/projects/{project_id}/evidence/{evidence_id}")
def get_evidence_detail(
    project_id: str, evidence_id: str, db: Annotated[Session, Depends(get_db_session)]
) -> dict[str, str]:
    repo = ProjectRepository(db)
    ev = repo.get_evidence(project_id, evidence_id)
    if ev is None:
        raise _api_error(404, "EVIDENCE_NOT_FOUND", "근거를 찾을 수 없습니다.")
    src = repo.get_source(project_id, ev.source_id)
    return {
        "evidence_id": ev.id,
        "source_type": "log" if src and src.kind in CONVERSATION_LOG_KINDS else "code",
        "locator": ev.locator,
        "version": src.version if src else "unknown",
        "safe_excerpt": ev.safe_excerpt or "",
    }


class CreateLearningSessionRequest(BaseModel):
    mode: str = "learning"
    goal: str = ""
    level: str | None = None


class SubmitLearningAnswerRequest(BaseModel):
    question_id: str = Field(min_length=1, max_length=64)
    answer: str = ""
    action: str = "answer"
    idempotency_key: str | None = Field(default=None, max_length=128)
    expected_attempt_version: int | None = Field(default=None, ge=0)


@router.post("/projects/{project_id}/learning-sessions", status_code=201)
def create_learning_session(
    project_id: str,
    body: CreateLearningSessionRequest,
    db: Annotated[Session, Depends(get_db_session)],
    cfg: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    try:
        return create_learning_session_service(
            db,
            cfg,
            project_id=project_id,
            mode=body.mode,
            goal=body.goal,
            level=body.level,
        )
    except LearningNotFoundError as exc:
        raise _api_error(404, exc.code, exc.message) from exc
    except (InsufficientGroundingError, LearningValidationError) as exc:
        raise _api_error(422, "INSUFFICIENT_GROUNDING", str(exc)) from exc


@router.post("/projects/{project_id}/learning-sessions/{session_id}/answers")
def submit_learning_answer(
    project_id: str,
    session_id: str,
    body: SubmitLearningAnswerRequest,
    db: Annotated[Session, Depends(get_db_session)],
    cfg: Annotated[Settings, Depends(get_settings)],
    idempotency_header: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> dict[str, Any]:
    idem_key = body.idempotency_key or idempotency_header
    try:
        return submit_learning_answer_service(
            db,
            cfg,
            project_id=project_id,
            session_id=session_id,
            question_id=body.question_id,
            answer=body.answer,
            action=body.action,
            idempotency_key=idem_key,
            expected_attempt_version=body.expected_attempt_version,
        )
    except LearningNotFoundError as exc:
        raise _api_error(404, exc.code, exc.message) from exc
    except AnswerTooLargeError as exc:
        raise _api_error(413, "ANSWER_TOO_LARGE", str(exc)) from exc
    except LearningValidationError as exc:
        raise _api_error(422, "INVALID_REQUEST", str(exc)) from exc
    except BaselineMismatchError as exc:
        raise _api_error(409, "BASELINE_MISMATCH", str(exc)) from exc
    except IdempotencyConflictError as exc:
        raise _api_error(409, "IDEMPOTENCY_CONFLICT", str(exc)) from exc
    except SessionClosedError as exc:
        raise _api_error(409, "SESSION_CLOSED", str(exc)) from exc
    except QuestionNotCurrentError as exc:
        raise _api_error(409, "QUESTION_NOT_CURRENT", str(exc)) from exc
    except QuestionNotClosedError as exc:
        raise _api_error(409, "QUESTION_NOT_CLOSED", str(exc)) from exc
    except LearningLLMFailureError as exc:
        raise _api_error(503, exc.code, exc.message) from exc


@router.get("/projects/{project_id}/learning-sessions/{session_id}")
def get_learning_session(
    project_id: str,
    session_id: str,
    db: Annotated[Session, Depends(get_db_session)],
    history_limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> dict[str, Any]:
    try:
        return get_learning_session_service(
            db,
            project_id=project_id,
            session_id=session_id,
            history_limit=history_limit,
        )
    except LearningNotFoundError as exc:
        raise _api_error(404, exc.code, exc.message) from exc


@router.get("/projects/{project_id}/learning-sessions/{session_id}/questions/{question_id}/record")
def get_learning_record_answer(
    project_id: str,
    session_id: str,
    question_id: str,
    db: Annotated[Session, Depends(get_db_session)],
) -> dict[str, Any]:
    """Record-based reference for a finished question (TC-68 P3, read-only review)."""
    try:
        return get_record_answer_service(
            db, project_id=project_id, session_id=session_id, question_id=question_id
        )
    except LearningNotFoundError as exc:
        raise _api_error(404, exc.code, exc.message) from exc
    except QuestionNotClosedError as exc:
        raise _api_error(409, "QUESTION_NOT_CLOSED", str(exc)) from exc


@router.delete("/projects/{project_id}/learning-sessions/{session_id}")
def delete_learning_session(
    project_id: str,
    session_id: str,
    db: Annotated[Session, Depends(get_db_session)],
) -> dict[str, bool]:
    deleted = delete_learning_session_service(
        db,
        project_id=project_id,
        session_id=session_id,
    )
    if not deleted:
        raise _api_error(404, "LEARNING_SESSION_NOT_FOUND", "학습 세션을 찾을 수 없습니다.")
    return {"deleted": True}


class CreateRemotePrivateProjectBody(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    consent_to_store_masked_excerpts: bool = False
    consent_to_builder_processing: bool = False
    consent_to_third_party_llm: bool = False
    repository_url: str | None = Field(default=None, max_length=500)


class PreviewRemoteLogsBody(BaseModel):
    raw_jsonl: str = Field(min_length=1)
    log_format: Literal["claude_code_jsonl", "plain_text"] = "claude_code_jsonl"
    redact_terms: list[str] = Field(default_factory=list)


class ConfirmRemoteLogsBody(BaseModel):
    raw_jsonl: str = Field(min_length=1)
    preview_tokens: list[str] = Field(min_length=1)
    log_format: Literal["claude_code_jsonl", "plain_text"] = "claude_code_jsonl"
    redact_terms: list[str] = Field(default_factory=list)


def _api_error_from_remote(exc: RemoteBridgeError) -> HTTPException:
    detail: dict[str, Any] = {
        "code": exc.code,
        "message": mask_sensitive_text(exc.message),
        "request_id": uuid.uuid4().hex[:12],
    }
    if exc.details:
        detail["details"] = exc.details
    return HTTPException(status_code=exc.status_code, detail=detail)


def _require_project_token(project_token: str | None) -> str:
    token = (project_token or "").strip()
    if not token:
        raise _api_error(401, "PROJECT_TOKEN_REQUIRED", "X-Project-Token 헤더가 필요합니다.")
    return token


def _remote_transport(request: Request) -> httpx.AsyncBaseTransport | None:
    return getattr(request.app.state, "remote_mcp_transport", None)


@router.post("/remote/private-projects", status_code=201)
async def create_remote_project(
    body: CreateRemotePrivateProjectBody,
    request: Request,
    cfg: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    try:
        return await create_remote_private_project(
            cfg,
            name=body.name,
            consent_to_store_masked_excerpts=body.consent_to_store_masked_excerpts,
            consent_to_builder_processing=body.consent_to_builder_processing,
            consent_to_third_party_llm=body.consent_to_third_party_llm,
            repository_url=body.repository_url,
            transport=_remote_transport(request),
        )
    except RemoteBridgeError as exc:
        raise _api_error_from_remote(exc) from exc


@router.post("/remote/private-projects/{project_id}/preview")
async def preview_remote_logs(
    project_id: str,
    body: PreviewRemoteLogsBody,
    request: Request,
    cfg: Annotated[Settings, Depends(get_settings)],
    project_token: Annotated[str | None, Header(alias="X-Project-Token")] = None,
) -> dict[str, Any]:
    token = _require_project_token(project_token)
    try:
        return await preview_remote_session_logs(
            cfg,
            project_id=project_id,
            project_token=token,
            content=body.raw_jsonl,
            log_format=body.log_format,
            redact_terms=body.redact_terms,
            transport=_remote_transport(request),
        )
    except RemoteBridgeError as exc:
        raise _api_error_from_remote(exc) from exc


@router.post("/remote/private-projects/{project_id}/confirm")
async def confirm_remote_logs(
    project_id: str,
    body: ConfirmRemoteLogsBody,
    request: Request,
    cfg: Annotated[Settings, Depends(get_settings)],
    project_token: Annotated[str | None, Header(alias="X-Project-Token")] = None,
) -> dict[str, Any]:
    token = _require_project_token(project_token)
    try:
        return await confirm_remote_session_logs(
            cfg,
            project_id=project_id,
            project_token=token,
            content=body.raw_jsonl,
            preview_tokens=body.preview_tokens,
            log_format=body.log_format,
            redact_terms=body.redact_terms,
            transport=_remote_transport(request),
        )
    except RemoteBridgeError as exc:
        raise _api_error_from_remote(exc) from exc


@router.get("/remote/private-projects/{project_id}/status")
async def remote_project_status(
    project_id: str,
    request: Request,
    cfg: Annotated[Settings, Depends(get_settings)],
    project_token: Annotated[str | None, Header(alias="X-Project-Token")] = None,
) -> dict[str, Any]:
    token = _require_project_token(project_token)
    try:
        return await get_remote_project_status(
            cfg,
            project_id=project_id,
            project_token=token,
            transport=_remote_transport(request),
        )
    except RemoteBridgeError as exc:
        raise _api_error_from_remote(exc) from exc


@router.post("/remote/private-projects/{project_id}/import")
async def import_remote_project(
    project_id: str,
    request: Request,
    db: Annotated[Session, Depends(get_db_session)],
    cfg: Annotated[Settings, Depends(get_settings)],
    project_token: Annotated[str | None, Header(alias="X-Project-Token")] = None,
) -> dict[str, Any]:
    token = _require_project_token(project_token)
    try:
        return await import_remote_private_project(
            cfg,
            db,
            project_id=project_id,
            project_token=token,
            transport=_remote_transport(request),
        )
    except RemoteBridgeError as exc:
        raise _api_error_from_remote(exc) from exc
