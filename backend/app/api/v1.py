"""V1.0 HTTP API routes (T01-19, T01-20, G-01~G-11, G-16)."""

from __future__ import annotations

import hmac
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agent.deterministic_plan import DeterministicPlan
from app.agent.harness import ExecutionBudget
from app.agent.investigation_loop import run_investigation
from app.core.config import Settings, get_settings
from app.db.models import (
    AgentRun,
    Claim,
    Evidence,
    Project,
    Source,
    ToolTrace,
)
from app.domain.source_kinds import CONVERSATION_LOG_KINDS, SOURCE_KIND_CLAUDE_CODE_JSONL
from app.repositories.project_repo import ProjectRepository
from app.security.masking import (
    mask_sensitive_text,
    sanitize_repository_ref_for_display,
    scan_sensitive_findings,
)
from app.services.llm_factory import LLMProjectContext, build_llm_client
from app.services.llm_guard import SensitiveDataBlockedError
from app.services.log_parser import LogParseError, normalize_speaker_role, parse_claude_code_jsonl
from app.services.repo_registration import RepoRegistrationError, validate_repo_registration
from app.services.report_service import build_project_report
from app.services.review_service import ReviewResumeError, submit_review_and_resume
from app.services.run_persistence import (
    build_unanalyzed_locator_windows,
    count_project_evidence_analysis,
    persist_investigation_outcome,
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


class CreateSourceBody(BaseModel):
    external_id: str = Field(min_length=1, max_length=255)
    raw_jsonl: str = Field(min_length=1)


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


@router.get("/projects")
def list_projects(
    db: Annotated[Session, Depends(get_db_session)],
) -> list[dict[str, Any]]:
    rows = db.scalars(select(Project).order_by(Project.created_at.desc())).all()
    out: list[dict[str, Any]] = []
    for p in rows:
        latest_run = db.scalar(
            select(AgentRun)
            .where(AgentRun.project_id == p.id)
            .order_by(AgentRun.created_at.desc())
            .limit(1)
        )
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
                "latest_run_state": latest_run.state if latest_run else None,
            }
        )
    return out


@router.post("/projects", status_code=201)
def create_project(
    body: CreateProjectBody,
    db: Annotated[Session, Depends(get_db_session)],
    cfg: Annotated[Settings, Depends(get_settings)],
) -> dict[str, str]:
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

    proj = Project(
        id=project_id,
        name=body.name.strip(),
        source_type=validated.source_type,
        repository_ref=validated.repository_ref,
        baseline_commit=validated.baseline_commit,
        allowed_scope=validated.allowed_scope,
        external_transfer_consent_at=datetime.now(UTC) if body.external_transfer_consent else None,
        consent_scope="masked_minimal_excerpt",
    )
    db.add(proj)
    db.commit()
    return {"project_id": proj.id}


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


@router.post("/projects/{project_id}/sources", status_code=201)
def create_source(
    project_id: str,
    body: CreateSourceBody,
    db: Annotated[Session, Depends(get_db_session)],
    cfg: Annotated[Settings, Depends(get_settings)],
) -> dict[str, str]:
    if db.get(Project, project_id) is None:
        raise _api_error(404, "PROJECT_NOT_FOUND", "프로젝트를 찾을 수 없습니다.")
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
        for f in scan_sensitive_findings(msg.text, locator=msg.locator):
            findings.append(f.model_dump(mode="json"))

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
        db.add(
            Evidence(
                id=uuid.uuid4().hex[:16],
                project_id=project_id,
                source_id=source.id,
                locator=msg.locator,
                safe_excerpt=mask_sensitive_text(msg.text)[:400],
                seq=next_seq + offset,
                speaker_role=normalize_speaker_role(msg.role),
                tool_names_json=list(msg.tool_names),
            )
        )
    db.commit()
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
    if proj.external_transfer_consent_at is None:
        # Fail closed before any run row or LLM client exists (G-05, P1-7).
        raise _api_error(
            422, "OUTBOUND_BLOCKED", "외부 전송 동의가 기록되지 않은 프로젝트는 조사할 수 없습니다."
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
        external_transfer_consent=proj.external_transfer_consent_at is not None,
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
    persist_investigation_outcome(
        db,
        project_id=proj.id,
        baseline_commit=proj.baseline_commit,
        goal=body.goal,
        result=result,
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
