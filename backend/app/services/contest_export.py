"""Read-only export of one private project for the local web app (Phase C6 TC-61, plan D1).

The local app sends a log to this server, the user runs the analysis in the builder, and the
local app then imports the result and keeps it (no 72-hour deletion locally). The existing
tools cannot rebuild a project: no tool lists every event (events not linked to a decision
are unreachable) or the window states, so a report rebuilt from them would differ from the
server's (C04). This service returns the stored rows of one table per page instead.

Boundaries:
- private projects only, `project_token` required (same check as every other tool, TC-22);
- read only, never writes;
- column allowlist per table: the token hash and submission fingerprints are never exported;
- stored text is exported as stored. It was masked when it was written, and re-masking here
  would make the imported report differ from the server's.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import (
    AgentRun,
    Claim,
    ClaimEvidence,
    DecisionEvent,
    DecisionRecord,
    DevelopmentEvent,
    EventEvidence,
    Evidence,
    ExtractionWindow,
    Review,
    Source,
)
from app.services.contest_mcp_tools import resolve_accessible_project
from app.tools.contest_mcp_common import (
    cap_tool_response,
    decode_cursor,
    encode_cursor,
    response_text_length,
)

EXPORT_VERSION = 1

_PROJECT_COLUMNS = (
    "id",
    "name",
    "source_type",
    "repository_ref",
    "baseline_commit",
    "allowed_scope",
    "consent_scope",
    "consent_to_store_masked_excerpts",
    "consent_to_builder_processing",
    "consent_to_third_party_llm",
    "created_at",
)

# table name -> (model, exported columns, order-by columns)
_TABLES: dict[str, tuple[Any, tuple[str, ...], tuple[str, ...]]] = {
    "sources": (
        Source,
        ("id", "kind", "external_id", "version", "collected_at", "content_hash",
         "validation_status", "scan_findings_json"),
        ("id",),
    ),
    "evidence": (
        Evidence,
        ("id", "source_id", "locator", "safe_excerpt", "content_hash", "analyzed_run_id", "seq",
         "speaker_role", "tool_names_json"),
        ("id",),
    ),
    "development_events": (
        DevelopmentEvent,
        ("id", "actor", "action", "occurred_at", "summary", "source_origin", "window_id",
         "quote_text", "attempt_count", "target_decision_event_id", "batch_index",
         "target_link_quote", "target_link_status", "unlinked_reason"),
        ("id",),
    ),
    "event_evidence": (
        EventEvidence,
        ("event_id", "evidence_id", "relation_status"),
        ("event_id", "evidence_id"),
    ),
    "decision_records": (
        DecisionRecord,
        ("id", "problem", "alternatives", "constraints", "decision", "state", "previous_id"),
        ("id",),
    ),
    "decision_events": (
        DecisionEvent,
        ("decision_id", "event_id", "relation_type", "status"),
        ("decision_id", "event_id", "relation_type"),
    ),
    "claims": (
        Claim,
        ("id", "statement", "verification_status", "uncertainty_reason", "decision_id",
         "claim_kind", "created_run_id"),
        ("id",),
    ),
    "claim_evidence": (
        ClaimEvidence,
        ("claim_id", "evidence_id", "relation_status"),
        ("claim_id", "evidence_id"),
    ),
    "reviews": (
        Review,
        ("id", "claim_id", "event_id", "review_status", "user_statement", "created_at"),
        ("id",),
    ),
    "agent_runs": (
        AgentRun,
        ("id", "mode", "goal", "baseline_commit", "state", "counters", "termination_reason",
         "model_version", "prompt_version", "created_at"),
        ("id",),
    ),
    "extraction_windows": (
        ExtractionWindow,
        ("id", "status", "rubric_version", "attempts", "rejected_count", "issued_at",
         "submitted_at"),
        ("id",),
    ),
}

# A window's locator/evidence lists grow with the window, so one window row could exceed the
# response cap. They are exported as one row per position instead (derived, read only).
WINDOW_ITEMS_TABLE = "extraction_window_items"

EXPORT_TABLES: tuple[str, ...] = (*_TABLES, WINDOW_ITEMS_TABLE)


def _jsonable(value: Any) -> Any:
    if isinstance(value, datetime | date):
        return value.isoformat()
    return value


def _row(obj: Any, columns: Sequence[str]) -> dict[str, Any]:
    return {col: _jsonable(getattr(obj, col)) for col in columns}


def _table_rows(db: Session, project_id: str, table: str) -> list[dict[str, Any]] | None:
    if table == WINDOW_ITEMS_TABLE:
        windows = db.scalars(
            select(ExtractionWindow)
            .where(ExtractionWindow.project_id == project_id)
            .order_by(ExtractionWindow.id)
        ).all()
        out: list[dict[str, Any]] = []
        for w in windows:
            locators = list(w.locator_list or [])
            evidence_ids = list(w.evidence_ids_json or [])
            for pos in range(max(len(locators), len(evidence_ids))):
                out.append({
                    "window_id": w.id,
                    "position": pos,
                    "locator": locators[pos] if pos < len(locators) else None,
                    "evidence_id": evidence_ids[pos] if pos < len(evidence_ids) else None,
                })
        return out
    spec = _TABLES.get(table)
    if spec is None:
        return None
    model, columns, order_cols = spec
    rows = db.scalars(
        select(model)
        .where(model.project_id == project_id)
        .order_by(*(getattr(model, c) for c in order_cols))
    ).all()
    return [_row(r, columns) for r in rows]


def _pack_page(
    envelope: dict[str, Any], rows: list[dict[str, Any]], *, offset: int, limit: int,
    max_chars: int,
) -> dict[str, Any]:
    """Fill a page with whole rows up to the cap. Rows are never shortened or dropped silently:
    the shared cap trims nested lists and could return an empty last page (found by the
    small-cap round-trip test), which would lose rows on import."""
    kept: list[dict[str, Any]] = []
    for row in rows[offset : offset + limit]:
        candidate = {**envelope, "items": [*kept, row], "offset": offset,
                     "total_count": len(rows), "has_more": True,
                     "next_cursor": encode_cursor(len(rows))}  # longest possible cursor
        if response_text_length(candidate) > max_chars:
            break
        kept.append(row)
    if not kept and offset < len(rows):
        return {
            "error": "EXPORT_ROW_TOO_LARGE",
            "message": "한 행이 응답 상한을 넘어 내보낼 수 없습니다.",
            "table": envelope.get("table"),
            "offset": offset,
        }
    next_offset = offset + len(kept)
    has_more = next_offset < len(rows)
    return {**envelope, "items": kept, "offset": offset, "total_count": len(rows),
            "has_more": has_more, "next_cursor": encode_cursor(next_offset) if has_more else None}


def export_private_project_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    project_token: str | None = None,
    table: str | None = None,
    cursor: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Without `table`: a manifest (project row + row count per table). With `table`: a page."""
    proj = resolve_accessible_project(db, project_id, project_token)
    if proj is None:
        return {"error": "PROJECT_NOT_FOUND", "message": "해당 프로젝트를 찾을 수 없습니다."}
    if proj.visibility != "private":
        return {
            "error": "EXPORT_PRIVATE_ONLY",
            "message": "내보내기는 비공개 프로젝트에만 쓸 수 있습니다.",
        }

    if table is None:
        counts = {
            name: int(
                db.scalar(
                    select(func.count()).select_from(model).where(model.project_id == proj.id)
                )
                or 0
            )
            for name, (model, _cols, _order) in _TABLES.items()
        }
        counts[WINDOW_ITEMS_TABLE] = len(_table_rows(db, proj.id, WINDOW_ITEMS_TABLE) or [])
        return cap_tool_response(
            {
                "export_version": EXPORT_VERSION,
                "project": _row(proj, _PROJECT_COLUMNS),
                "tables": counts,
                "notice": (
                    "로컬 앱 가져오기 전용입니다. 각 표를 table 인자로 페이지 단위 조회하세요. "
                    "저장된 값은 저장 시 마스킹된 그대로입니다."
                ),
            },
            max_chars=settings.mcp_max_response_chars,
        )

    rows = _table_rows(db, proj.id, table)
    if rows is None:
        return {
            "error": "INVALID_TABLE",
            "message": "지원하지 않는 표입니다.",
            "allowed_tables": list(EXPORT_TABLES),
        }
    try:
        offset = decode_cursor(cursor)
    except ValueError as exc:
        return {"error": "INVALID_CURSOR", "message": str(exc)}
    page_limit = settings.mcp_default_page_size if limit is None else limit
    page_limit = max(1, min(page_limit, settings.mcp_max_page_size))
    return _pack_page(
        {"export_version": EXPORT_VERSION, "project_id": proj.id, "table": table},
        rows,
        offset=offset,
        limit=page_limit,
        max_chars=settings.mcp_max_response_chars,
    )
