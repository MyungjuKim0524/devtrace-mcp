"""Deterministic contest MCP tool service functions (TC-03, ADR-016).

Reuses report_service, evidence_verifier, git_tools, masking, and pagination/cap helpers.
Never calls LLMs or exposes raw logs / absolute local paths.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import DecisionEvent, DecisionRecord, DevelopmentEvent, Evidence, Project, Source
from app.security.masking import mask_sensitive_text
from app.services.evidence_verifier import verify_evidence_references
from app.services.report_service import build_project_report
from app.tools.contest_mcp_common import cap_tool_response, paginate_items
from app.tools.git_tools import get_repository_tree
from app.tools.scope_guard import ToolScopeContext, ToolScopeError

_VALID_STATUSES = {
    "DIRECT_OBSERVED",
    "CORROBORATED",
    "INFERRED",
    "USER_STATED",
    "UNDETERMINED",
}
_CONFIG_FILENAMES = {
    "pyproject.toml",
    "package.json",
    "tsconfig.json",
    "alembic.ini",
    "dockerfile",
    ".env.example",
    "requirements.lock",
    "requirements.txt",
    "cargo.toml",
    "go.mod",
}
_ENTRYPOINT_FILENAMES = {
    "main.py",
    "app.py",
    "server.py",
    "cli.py",
    "index.ts",
    "index.tsx",
    "index.js",
    "app.tsx",
}
_SEMANTIC_NOTICE = (
    "의미 지지 여부는 검사하지 않습니다. "
    "근거 존재·동일 프로젝트·기준 커밋 일치·상태 정합성만 검증했습니다."
)


def _mask(text: str) -> str:
    return mask_sensitive_text(text)


def list_demo_projects_service(
    db: Session,
    settings: Settings,
    *,
    cursor: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    rows = db.scalars(select(Project).order_by(Project.created_at.desc())).all()
    items = [
        {
            "project_id": p.id,
            "name": _mask(p.name),
            "source_type": p.source_type,
            "baseline_commit": p.baseline_commit,
        }
        for p in rows
    ]
    try:
        page = paginate_items(
            items,
            cursor=cursor,
            limit=limit,
            default_limit=settings.mcp_default_page_size,
            max_limit=settings.mcp_max_page_size,
        )
    except ValueError as exc:
        return {"error": "INVALID_CURSOR", "message": str(exc)}
    return cap_tool_response(page, max_chars=settings.mcp_max_response_chars)


def get_contribution_report_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    cursor: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    report = build_project_report(db, project_id)
    if report is None:
        return {"error": "PROJECT_NOT_FOUND", "message": "해당 프로젝트를 찾을 수 없습니다."}

    all_claims = [c.model_dump(mode="json") for c in report.claims]
    for item in all_claims:
        item["statement"] = _mask(str(item.get("statement", "")))
        if item.get("uncertainty_reason"):
            item["uncertainty_reason"] = _mask(str(item["uncertainty_reason"]))

    status_counts = dict(Counter(str(c.get("verification_status", "")) for c in all_claims))
    try:
        page = paginate_items(
            all_claims,
            cursor=cursor,
            limit=limit,
            default_limit=settings.mcp_default_page_size,
            max_limit=settings.mcp_max_page_size,
        )
    except ValueError as exc:
        return {"error": "INVALID_CURSOR", "message": str(exc)}

    payload = {
        "project_id": report.project_id,
        "baseline_commit": report.baseline_commit,
        "event_count": len(report.events),
        "decision_count": len(report.decisions),
        "status_counts": status_counts,
        **page,
    }
    return cap_tool_response(payload, max_chars=settings.mcp_max_response_chars)


def search_evidence_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    query: str = "",
    source_kind: str | None = None,
    cursor: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    if db.get(Project, project_id) is None:
        return {"error": "PROJECT_NOT_FOUND", "message": "해당 프로젝트를 찾을 수 없습니다."}

    stmt = (
        select(Evidence, Source)
        .join(Source, Evidence.source_id == Source.id)
        .where(Evidence.project_id == project_id)
        .order_by(Evidence.id.asc())
    )
    if source_kind:
        stmt = stmt.where(Source.kind == source_kind.strip())

    q = query.strip().lower()
    matched: list[dict[str, Any]] = []
    for ev, src in db.execute(stmt).all():
        excerpt = _mask(ev.safe_excerpt)
        locator = ev.locator
        if q and q not in excerpt.lower() and q not in locator.lower():
            continue
        matched.append(
            {
                "evidence_id": ev.id,
                "source_kind": src.kind,
                "locator": locator,
                "version": src.version,
                "safe_excerpt": excerpt[:300],
            }
        )

    try:
        page = paginate_items(
            matched,
            cursor=cursor,
            limit=limit,
            default_limit=settings.mcp_default_page_size,
            max_limit=settings.mcp_max_page_size,
        )
    except ValueError as exc:
        return {"error": "INVALID_CURSOR", "message": str(exc)}
    return cap_tool_response(
        {"project_id": project_id, **page},
        max_chars=settings.mcp_max_response_chars,
    )


def get_evidence_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    evidence_id: str,
) -> dict[str, Any]:
    row = db.execute(
        select(Evidence, Source)
        .join(Source, Evidence.source_id == Source.id)
        .where(Evidence.project_id == project_id, Evidence.id == evidence_id)
    ).first()
    if row is None:
        return {
            "error": "EVIDENCE_NOT_FOUND",
            "message": "해당 프로젝트의 근거를 찾을 수 없습니다.",
        }
    ev, src = row
    payload = {
        "project_id": project_id,
        "evidence_id": ev.id,
        "source_id": src.id,
        "source_kind": src.kind,
        "locator": ev.locator,
        "version": src.version,
        "content_hash": ev.content_hash,
        "safe_excerpt": _mask(ev.safe_excerpt),
    }
    return cap_tool_response(payload, max_chars=settings.mcp_max_response_chars)


def get_decision_trace_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    decision_id: str,
) -> dict[str, Any]:
    dec = db.scalar(
        select(DecisionRecord).where(
            DecisionRecord.project_id == project_id,
            DecisionRecord.id == decision_id,
        )
    )
    if dec is None:
        return {"error": "DECISION_NOT_FOUND", "message": "해당 결정을 찾을 수 없습니다."}

    links = db.execute(
        select(DecisionEvent, DevelopmentEvent)
        .join(
            DevelopmentEvent,
            (DecisionEvent.project_id == DevelopmentEvent.project_id)
            & (DecisionEvent.event_id == DevelopmentEvent.id),
        )
        .where(
            DecisionEvent.project_id == project_id,
            DecisionEvent.decision_id == decision_id,
        )
    ).all()

    timeline = [
        {
            "event_id": ev.id,
            "relation_type": link.relation_type,
            "status": link.status,
            "actor": ev.actor,
            "action": ev.action,
            "occurred_at": ev.occurred_at.isoformat() if ev.occurred_at else None,
            "summary": _mask(ev.summary),
        }
        for link, ev in links
    ]
    payload = {
        "project_id": project_id,
        "decision_id": dec.id,
        "problem": _mask(dec.problem),
        "alternatives": [_mask(str(a)) for a in (dec.alternatives or [])],
        "constraints": [_mask(str(c)) for c in (dec.constraints or [])],
        "decision": _mask(dec.decision),
        "state": dec.state,
        "previous_id": dec.previous_id,
        "linked_events": timeline,
    }
    return cap_tool_response(payload, max_chars=settings.mcp_max_response_chars)


def verify_claim_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    statement: str,
    evidence_ids: list[str],
    claimed_status: str,
) -> dict[str, Any]:
    proj = db.get(Project, project_id)
    if proj is None:
        return cap_tool_response(
            {
                "project_id": project_id,
                "verdict": "REJECTED",
                "claimed_status": claimed_status,
                "effective_status": "UNDETERMINED",
                "verified_evidence_ids": [],
                "rejected_refs": list(evidence_ids),
                "reasons": ["프로젝트를 찾을 수 없습니다."],
                "semantic_support_checked": False,
                "notice": _SEMANTIC_NOTICE,
            },
            max_chars=settings.mcp_max_response_chars,
        )

    if claimed_status not in _VALID_STATUSES:
        return cap_tool_response(
            {
                "project_id": project_id,
                "statement": _mask(statement),
                "verdict": "REJECTED",
                "claimed_status": claimed_status,
                "effective_status": "UNDETERMINED",
                "verified_evidence_ids": [],
                "rejected_refs": list(evidence_ids),
                "reasons": ["지원하지 않는 검증 상태 라벨입니다."],
                "semantic_support_checked": False,
                "notice": _SEMANTIC_NOTICE,
            },
            max_chars=settings.mcp_max_response_chars,
        )

    ref_res = verify_evidence_references(
        db,
        project_id=project_id,
        baseline_commit=proj.baseline_commit,
        evidence_ids=evidence_ids,
    )
    if not ref_res.valid:
        return cap_tool_response(
            {
                "project_id": project_id,
                "statement": _mask(statement),
                "verdict": "REJECTED",
                "claimed_status": claimed_status,
                "effective_status": "UNDETERMINED",
                "verified_evidence_ids": ref_res.verified_evidence_ids,
                "rejected_refs": ref_res.rejected_refs,
                "reasons": [ref_res.reason or "근거 참조 검증에 실패했습니다."],
                "semantic_support_checked": False,
                "notice": _SEMANTIC_NOTICE,
            },
            max_chars=settings.mcp_max_response_chars,
        )

    # Check independent source count for CORROBORATED consistency
    src_rows = db.execute(
        select(Source.id, Source.kind)
        .join(Evidence, Evidence.source_id == Source.id)
        .where(
            Evidence.project_id == project_id,
            Evidence.id.in_(ref_res.verified_evidence_ids),
        )
    ).all()
    distinct_sources = {sid for sid, _ in src_rows}
    distinct_kinds = {kind for _, kind in src_rows}

    reasons: list[str] = []
    verdict = "VERIFIED"
    effective_status = claimed_status
    if claimed_status == "CORROBORATED" and len(distinct_sources) < 2:
        verdict = "DOWNGRADED"
        if distinct_kinds <= {"claude_log", "user_statement"}:
            effective_status = "INFERRED"
        else:
            effective_status = "DIRECT_OBSERVED"
        reasons.append(
            "CORROBORATED 상태는 서로 다른 2개 이상의 독립 출처(Source) 근거가 필요해 "
            f"{effective_status}로 하향 조정되었습니다."
        )

    return cap_tool_response(
        {
            "project_id": project_id,
            "baseline_commit": proj.baseline_commit,
            "statement": _mask(statement),
            "verdict": verdict,
            "claimed_status": claimed_status,
            "effective_status": effective_status,
            "verified_evidence_ids": ref_res.verified_evidence_ids,
            "rejected_refs": [],
            "independent_source_count": len(distinct_sources),
            "reasons": reasons,
            "semantic_support_checked": False,
            "notice": _SEMANTIC_NOTICE,
        },
        max_chars=settings.mcp_max_response_chars,
    )


def _resolve_repo_root_for_structure(proj: Project, settings: Settings) -> Path | None:
    if proj.source_type == "local_path":
        candidate = Path(proj.repository_ref)
        return candidate if candidate.is_dir() else None
    cloned = settings.repos_dir / proj.id
    return cloned if cloned.is_dir() else None


def get_project_structure_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
) -> dict[str, Any]:
    proj = db.get(Project, project_id)
    if proj is None:
        return {"error": "PROJECT_NOT_FOUND", "message": "해당 프로젝트를 찾을 수 없습니다."}

    files: list[str] = []
    source_mode = "git_tree"
    repo_root = _resolve_repo_root_for_structure(proj, settings)
    if repo_root is not None:
        ctx = ToolScopeContext(
            project_id=proj.id,
            baseline_commit=proj.baseline_commit,
            allowed_scope=proj.allowed_scope,
            repo_root=repo_root,
        )
        try:
            tree_res = get_repository_tree(ctx, path="", depth=3, limit=200)
            files = [str(f) for f in tree_res.get("files", [])]  # type: ignore[union-attr]
        except ToolScopeError:
            files = []

    if not files:
        source_mode = "evidence_locators"
        locators = db.scalars(
            select(Evidence.locator).where(Evidence.project_id == project_id)
        ).all()
        files = sorted({loc.split("#", 1)[0] for loc in locators if "/" in loc or "." in loc})[:200]

    top_dirs = sorted({f.split("/", 1)[0] for f in files if "/" in f})
    configs = [f for f in files if Path(f).name.lower() in _CONFIG_FILENAMES]
    entry_points = [f for f in files if Path(f).name.lower() in _ENTRYPOINT_FILENAMES]

    payload = {
        "project_id": proj.id,
        "baseline_commit": proj.baseline_commit,
        "source_mode": source_mode,
        "file_count": len(files),
        "top_directories": top_dirs[:30],
        "config_files": configs[:20],
        "entry_points": entry_points[:20],
    }
    return cap_tool_response(payload, max_chars=settings.mcp_max_response_chars)
