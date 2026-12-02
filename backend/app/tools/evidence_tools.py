"""Test record & internal DB evidence lookup tools (T01-10)."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Evidence
from app.security.masking import mask_sensitive_text
from app.tools.scope_guard import ToolScopeContext


def get_test_evidence(
    ctx: ToolScopeContext,
    test_records: list[dict[str, str]] | None,
    *,
    query: str | None = None,
) -> dict[str, object]:
    """Return provided test records only; explicitly report missing_material if none exist."""
    if not test_records:
        return {
            "status": "missing_material",
            "project_id": ctx.project_id,
            "records": [],
            "message": "제공된 테스트 기록이 없습니다.",
        }
    q = (query or "").strip().lower()
    matched = [
        {
            "locator": rec.get("locator", "test:unknown"),
            "result": rec.get("result", "unknown"),
            "safe_summary": mask_sensitive_text(rec.get("summary", ""))[:300],
        }
        for rec in test_records
        if not q or q in rec.get("summary", "").lower() or q in rec.get("locator", "").lower()
    ]
    return {"status": "success", "project_id": ctx.project_id, "records": matched}


def search_evidence(
    ctx: ToolScopeContext,
    session: Session,
    *,
    query: str,
    limit: int = 20,
) -> dict[str, object]:
    """Search internal Evidence rows strictly scoped to ctx.project_id."""
    capped = max(1, min(limit, 50))
    stmt = (
        select(Evidence)
        .where(Evidence.project_id == ctx.project_id)
        .limit(capped)
    )
    rows = session.scalars(stmt).all()
    q = query.strip().lower()
    items = [
        {
            "evidence_id": row.id,
            "locator": row.locator,
            "safe_excerpt": mask_sensitive_text(row.safe_excerpt or "")[:300],
        }
        for row in rows
        if not q or q in row.locator.lower() or q in (row.safe_excerpt or "").lower()
    ]
    return {"status": "success", "project_id": ctx.project_id, "items": items}
