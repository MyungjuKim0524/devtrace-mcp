"""Builder-side blind log window issuance and extraction validation (TC-34, ADR-022)."""

from __future__ import annotations

import secrets
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.agent.event_extractor import ExtractedEvent
from app.agent.semantic_verifier import verify_claim_semantics
from app.core.config import Settings
from app.db.models import (
    AgentRun,
    Claim,
    ClaimEvidence,
    DevelopmentEvent,
    EventEvidence,
    Evidence,
    ExtractionWindow,
    InvestigationJob,
)
from app.domain.capabilities import project_has_verified_log
from app.domain.consent import resolve_project_consent
from app.security.masking import mask_sensitive_text
from app.services.contest_mcp_tools import resolve_accessible_project
from app.services.event_validation import validate_event_against_evidence
from app.services.evidence_verifier import resolve_verified_claim_evidence
from app.services.quote_grounding import check_quote_in_excerpt
from app.services.repo_context import resolve_crosscheck_repo_context
from app.services.run_persistence import (
    build_unanalyzed_locator_windows,
    claim_source_groups,
    collect_event_link_facts,
    compute_has_code_or_tool_evidence,
    count_project_evidence_analysis,
    generate_decision_claims,
    reconcile_status_with_linked_groups,
    rederive_project_decisions,
)
from app.services.window_delivery import WINDOW_DELIVERY
from app.tools.contest_mcp_common import cap_tool_response, encode_cursor, paginate_items

RUBRIC_VERSION = "extract_events.v1"
# Actor/action/speaker rules live in app.services.event_validation (TC-55, shared by all paths).
TOOL_CALL_MARKER_NOTE = (
    "masked_text가 '[도구 호출: ...]' 형식인 항목은 본문 없이 도구 호출만 있는 메시지에 대해 "
    "서버가 생성한 표식이며 원문이 아닙니다. "
    "인용(quote)은 이 표식 문자열 그대로 사용할 수 있습니다."
)

_EXTRACTION_RUBRIC = (
    "각 사건은 창에 포함된 locator와 원문 인용(quote)을 반드시 포함해야 합니다. "
    "actor는 메시지 speaker_role과 일치해야 합니다(user->HUMAN_INTERFACE, "
    "assistant->AI, tool->AI, unknown->UNKNOWN). speaker_role=tool은 도구 실행 결과"
    "(tool_result)이며 사람의 발화가 아니므로 action은 VERIFY만 허용합니다. "
    "action은 REQUEST, CONSTRAIN, PROPOSE, "
    "COMPARE, CHALLENGE, DECIDE, APPROVE, REJECT, IMPLEMENT, VERIFY, REVISE 중 하나입니다. "
    "'[도구 호출: ...]' 형식의 masked_text는 서버가 생성한 표식이며 원문이 아닙니다"
    "(본문 없는 도구 호출 메시지). "
    "조사 목표·기존 주장·결정 정보는 블라인드 원칙(S5)으로 제공하지 않습니다."
)


def _exhaust_capped_issued_windows(
    db: Session,
    *,
    project_id: str,
    max_attempts: int,
) -> None:
    """Transition any ISSUED windows that have reached `max_attempts` to EXHAUSTED."""
    issued = db.scalars(
        select(ExtractionWindow).where(
            ExtractionWindow.project_id == project_id,
            ExtractionWindow.status == "ISSUED",
            ExtractionWindow.attempts >= max_attempts,
        )
    ).all()
    if issued:
        for win in issued:
            win.status = "EXHAUSTED"
        db.commit()


_BOUND_WINDOW_STATUSES = ("SUBMITTED", "SUBMITTED_EMPTY", "EXHAUSTED", "ISSUED")


def _excluded_window_evidence_ids(db: Session, *, project_id: str) -> set[str]:
    """Return evidence IDs already bound to any window (TC-50).

    SUBMITTED, SUBMITTED_EMPTY and EXHAUSTED windows are done; ISSUED windows are still open
    and must be finished (or exhausted) before their messages could be offered again. Excluding
    ISSUED evidence prevents a new, overlapping window from being issued after more log chunks
    are appended (review #4: same message extracted twice).
    """
    rows = db.scalars(
        select(ExtractionWindow).where(
            ExtractionWindow.project_id == project_id,
            ExtractionWindow.status.in_(_BOUND_WINDOW_STATUSES),
        )
    ).all()
    return {eid for w in rows for eid in (w.evidence_ids_json or [])}


def _issued_windows_oldest_first(db: Session, *, project_id: str) -> list[ExtractionWindow]:
    return list(
        db.scalars(
            select(ExtractionWindow)
            .where(
                ExtractionWindow.project_id == project_id,
                ExtractionWindow.status == "ISSUED",
            )
            .order_by(ExtractionWindow.issued_at.asc(), ExtractionWindow.id.asc())
        ).all()
    )


def _submitted_locator_owner(
    db: Session, *, project_id: str, exclude_window_id: str
) -> set[str]:
    """Evidence IDs already owned by another SUBMITTED window (TC-50 defense)."""
    rows = db.scalars(
        select(ExtractionWindow).where(
            ExtractionWindow.project_id == project_id,
            ExtractionWindow.status == "SUBMITTED",
            ExtractionWindow.id != exclude_window_id,
        )
    ).all()
    return {eid for w in rows for eid in (w.evidence_ids_json or [])}


def _count_remaining_windows(db: Session, *, project_id: str) -> int:
    """Open (ISSUED) windows plus windows that could still be issued from unbound messages."""
    issued = _issued_windows_oldest_first(db, project_id=project_id)
    fresh = build_unanalyzed_locator_windows(
        db,
        project_id=project_id,
        exclude_evidence_ids=_excluded_window_evidence_ids(db, project_id=project_id),
    )
    return len(issued) + len(fresh)


def _count_exhausted_windows_and_messages(
    db: Session, *, project_id: str
) -> tuple[int, int]:
    """Return (exhausted_window_count, exhausted_message_count) for a project."""
    rows = db.scalars(
        select(ExtractionWindow).where(
            ExtractionWindow.project_id == project_id,
            ExtractionWindow.status == "EXHAUSTED",
        )
    ).all()
    ev_ids = {eid for w in rows for eid in (w.evidence_ids_json or [])}
    return len(rows), len(ev_ids)


def _ensure_finalize_job(
    db: Session, *, project_id: str, run: AgentRun, summary: dict[str, Any]
) -> str:
    """Return the COMPLETED InvestigationJob id that wraps a builder finalize run.

    The builder path does not go through the async job queue, but `get_investigation_status`
    (and its TC-36 `include_trace`) is keyed by `job_id`. A completed job row bound to the
    run makes the execution trace reachable without changing any tool's required arguments.
    """
    existing = db.scalar(
        select(InvestigationJob)
        .where(InvestigationJob.project_id == project_id, InvestigationJob.run_id == run.id)
        .order_by(InvestigationJob.created_at.asc(), InvestigationJob.id.asc())
        .limit(1)
    )
    if existing is not None:
        return existing.id
    now = datetime.now(UTC)
    job_id = f"inv-{uuid.uuid4().hex[:12]}"
    db.add(
        InvestigationJob(
            id=job_id,
            project_id=project_id,
            run_id=run.id,
            status="COMPLETED",
            goal=run.goal,
            summary={"mode": "finalize_builder_extraction", **summary},
            created_at=now,
            updated_at=now,
        )
    )
    db.commit()
    return job_id


def _reused_finalize_response(
    db: Session, settings: Settings, *, project_id: str, run: AgentRun
) -> dict[str, Any]:
    """Return the previous finalize result unchanged (TC-51 (1): idempotent re-call).

    No new AgentRun or summary claim is created when no window was submitted since the last
    finalize. Window/message counts are read live; run aggregates come from the stored run.
    """
    counters = dict(run.counters or {})
    summary_claim = db.scalar(
        select(Claim)
        .where(
            Claim.project_id == project_id,
            Claim.created_run_id == run.id,
            Claim.claim_kind == "summary",
        )
        .limit(1)
    )
    decision_claim_count = len(
        db.scalars(
            select(Claim.id).where(
                Claim.project_id == project_id,
                Claim.created_run_id == run.id,
                Claim.claim_kind == "decision",
            )
        ).all()
    )
    exhausted_win_cnt, exhausted_msg_cnt = _count_exhausted_windows_and_messages(
        db, project_id=project_id
    )
    ev_counts = count_project_evidence_analysis(db, project_id)
    job_id = _ensure_finalize_job(
        db,
        project_id=project_id,
        run=run,
        summary={
            "submitted_windows": int(counters.get("submitted_windows", 0)),
            "event_count": int(counters.get("event_count", 0)),
            "decision_count": int(counters.get("decision_count", 0)),
            "decision_claim_count": int(
                counters.get("decision_claim_count", decision_claim_count)
            ),
        },
    )
    return cap_tool_response(
        {
            "accepted": True,
            "reused": True,
            "job_id": job_id,
            "reused_reason": (
                "마지막 최종 판정 이후 새로 제출된 창이 없어 직전 실행 결과를 반환합니다."
            ),
            "mode": "finalize_builder_extraction",
            "project_id": project_id,
            "run_id": run.id,
            "status": "COMPLETED",
            "status_label": "완료",
            "submitted_windows": int(counters.get("submitted_windows", 0)),
            "empty_submitted_windows": int(counters.get("empty_submitted_windows", 0)),
            "empty_submitted_messages": int(counters.get("empty_submitted_messages", 0)),
            "empty_submitted_label": "사건 없음으로 제출",
            "unsubmitted_windows": _count_remaining_windows(db, project_id=project_id),
            "exhausted_windows": exhausted_win_cnt,
            "exhausted_messages": exhausted_msg_cnt,
            "unanalyzed_exhausted_label": "미분석(시도 소진)",
            **ev_counts,
            "event_count": int(counters.get("event_count", 0)),
            "decision_count": int(counters.get("decision_count", 0)),
            "decision_claim_count": int(
                counters.get("decision_claim_count", decision_claim_count)
            ),
            "claim_id": summary_claim.id if summary_claim is not None else None,
            "verification_status": (
                summary_claim.verification_status if summary_claim is not None else None
            ),
            "uncertainty_reason": (
                summary_claim.uncertainty_reason if summary_claim is not None else None
            ),
        },
        max_chars=settings.mcp_max_response_chars,
    )


def get_log_window_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    project_token: str | None = None,
    cursor: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Issue the next unanalyzed blind log window for builder-side extraction (TC-34 S2/S5)."""
    proj = resolve_accessible_project(db, project_id, project_token)
    if proj is None:
        return {"error": "PROJECT_NOT_FOUND", "message": "프로젝트를 찾을 수 없습니다."}
    if proj.visibility != "private":
        return {
            "error": "PRIVATE_PROJECT_ONLY",
            "message": "비공개 로그 프로젝트에서만 사용할 수 있습니다.",
        }
    if not resolve_project_consent(proj).allows_builder_processing:
        return {
            "error": "CONSENT_REQUIRED",
            "message": "빌더 처리 동의(consent_to_builder_processing)가 필요합니다.",
        }
    if not project_has_verified_log(db, project_id):
        return {
            "error": "LOG_REQUIRED",
            "message": (
                "역할 분석을 실행하려면 검증된 대화 로그가 필요합니다. "
                "먼저 submit_session_log로 로그를 제출하세요."
            ),
        }

    _exhaust_capped_issued_windows(
        db, project_id=project_id, max_attempts=settings.builder_window_max_attempts
    )
    # TC-50: an open (ISSUED) window is always re-served first (oldest first) so a window that
    # overlaps it can never be issued. New windows are computed only from unbound messages.
    issued_windows = _issued_windows_oldest_first(db, project_id=project_id)
    excluded_ids = _excluded_window_evidence_ids(db, project_id=project_id)
    windows = build_unanalyzed_locator_windows(
        db, project_id=project_id, exclude_evidence_ids=excluded_ids
    )
    if not issued_windows and not windows:
        exhausted_win_cnt, exhausted_msg_cnt = _count_exhausted_windows_and_messages(
            db, project_id=project_id
        )
        return cap_tool_response(
            {
                "project_id": project_id,
                "window_id": None,
                "status": "NOTHING_TO_ANALYZE",
                "message": "분석할 미분석 로그 창이 없습니다.",
                "rubric_version": RUBRIC_VERSION,
                "items": [],
                "remaining_windows": 0,
                "exhausted_windows": exhausted_win_cnt,
                "exhausted_messages": exhausted_msg_cnt,
                "next_cursor": None,
            },
            max_chars=settings.mcp_max_response_chars,
        )

    remaining_windows = len(issued_windows) + len(windows)
    if issued_windows:
        win_row = issued_windows[0]
        ev_rows = db.scalars(
            select(Evidence)
            .where(
                Evidence.project_id == project_id,
                Evidence.id.in_(list(win_row.evidence_ids_json or [])),
            )
            .order_by(Evidence.seq.asc(), Evidence.id.asc())
        ).all()
    else:
        target_win = windows[0]
        ev_rows = db.scalars(
            select(Evidence)
            .where(Evidence.project_id == project_id, Evidence.id.in_(target_win.evidence_ids))
            .order_by(Evidence.seq.asc(), Evidence.id.asc())
        ).all()
        win_row = ExtractionWindow(
            id=f"win-{secrets.token_hex(8)}",
            project_id=project_id,
            status="ISSUED",
            locator_list=[ev.locator for ev in ev_rows],
            evidence_ids_json=[ev.id for ev in ev_rows],
            rubric_version=RUBRIC_VERSION,
            attempts=0,
            rejected_count=0,
        )
        db.add(win_row)
        db.commit()

    items = [
        {
            "evidence_id": ev.id,
            "locator": ev.locator,
            "speaker_role": ev.speaker_role,
            "has_tool_calls": bool(ev.tool_names_json),
            "tool_names": list(ev.tool_names_json or []),
            "masked_text": mask_sensitive_text(ev.safe_excerpt or ""),
        }
        for ev in ev_rows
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

    # S5 Blind guarantee: never include project goal, existing claims, decisions, or events.
    response = cap_tool_response(
        {
            "project_id": project_id,
            "window_id": win_row.id,
            "status": win_row.status,
            "rubric_version": win_row.rubric_version,
            "extraction_rubric": _EXTRACTION_RUBRIC,
            "tool_call_marker_note": TOOL_CALL_MARKER_NOTE,
            "attempts": win_row.attempts,
            "max_attempts": settings.builder_window_max_attempts,
            "remaining_windows": remaining_windows,
            "total_messages_in_window": len(items),
            # offset/has_more let cap_tool_response compute the right next_cursor when it has
            # to drop trailing items to fit the builder's 6,000-char limit (pages >= 2).
            "offset": page["offset"],
            "has_more": page["has_more"],
            "items": page["items"],
            "next_cursor": page["next_cursor"],
        },
        max_chars=settings.mcp_max_response_chars,
    )
    # ADR-027: remember only what actually reached the client (after the response cap).
    delivered = response.get("items")
    if isinstance(delivered, list):
        WINDOW_DELIVERY.record(
            win_row.id,
            (it.get("evidence_id") for it in delivered if isinstance(it, dict)),
        )
    return response


def submit_extracted_events_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    window_id: str,
    events: list[dict[str, Any]],
    project_token: str | None = None,
) -> dict[str, Any]:
    """Validate and append builder-extracted events for an issued window (TC-34 S1/S3/S4/S6)."""
    proj = resolve_accessible_project(db, project_id, project_token)
    if proj is None:
        return {"error": "PROJECT_NOT_FOUND", "message": "프로젝트를 찾을 수 없습니다."}
    if proj.visibility != "private":
        return {
            "error": "PRIVATE_PROJECT_ONLY",
            "message": "비공개 로그 프로젝트에서만 사용할 수 있습니다.",
        }
    if not resolve_project_consent(proj).allows_builder_processing:
        return {
            "error": "CONSENT_REQUIRED",
            "message": "빌더 처리 동의(consent_to_builder_processing)가 필요합니다.",
        }
    if not project_has_verified_log(db, project_id):
        return {
            "error": "LOG_REQUIRED",
            "message": (
                "역할 분석을 실행하려면 검증된 대화 로그가 필요합니다. "
                "먼저 submit_session_log로 로그를 제출하세요."
            ),
        }

    win_row = db.scalar(
        select(ExtractionWindow).where(
            ExtractionWindow.project_id == project_id,
            ExtractionWindow.id == window_id,
        )
    )
    if win_row is None:
        return {"error": "WINDOW_NOT_FOUND", "message": "해당 추출 창을 찾을 수 없습니다."}
    if win_row.status in {"SUBMITTED", "SUBMITTED_EMPTY"}:
        return {
            "error": "WINDOW_ALREADY_SUBMITTED",
            "message": "이미 제출 완료된 창은 덮어쓸 수 없습니다(추가 전용).",
        }
    if (
        win_row.status == "EXHAUSTED"
        or win_row.attempts >= settings.builder_window_max_attempts
    ):
        if win_row.status != "EXHAUSTED":
            win_row.status = "EXHAUSTED"
            db.commit()
        return {
            "error": "MAX_WINDOW_ATTEMPTS_EXCEEDED",
            "message": (
                f"창별 최대 제출 시도 수({settings.builder_window_max_attempts}회)를 초과했습니다."
            ),
        }

    # ADR-027: a window may span several get_log_window pages. Refuse (without spending an
    # attempt) until every message of the window was delivered, so a submission made after
    # reading only the first page cannot close the window over unread messages.
    ordered_ids = list(
        db.scalars(
            select(Evidence.id)
            .where(
                Evidence.project_id == project_id,
                Evidence.id.in_(list(win_row.evidence_ids_json or [])),
            )
            .order_by(Evidence.seq.asc(), Evidence.id.asc())
        ).all()
    )
    undelivered = WINDOW_DELIVERY.first_undelivered(win_row.id, ordered_ids)
    if undelivered is not None:
        first_offset, missing_count = undelivered
        return {
            "error": "WINDOW_PAGES_NOT_READ",
            "message": (
                f"이 창의 메시지 {missing_count}건을 아직 받지 않았습니다. "
                "get_log_window(cursor=next_cursor)로 같은 창의 나머지 메시지를 받은 뒤 "
                "다시 제출하세요(시도 횟수는 차감되지 않았습니다)."
            ),
            "window_id": win_row.id,
            "unread_messages": missing_count,
            "total_messages_in_window": len(ordered_ids),
            "next_cursor": encode_cursor(first_offset),
            "attempts": win_row.attempts,
        }

    win_row.attempts += 1
    if len(events) > settings.builder_max_events_per_window:
        if win_row.attempts >= settings.builder_window_max_attempts:
            win_row.status = "EXHAUSTED"
        db.commit()
        return {
            "error": "TOO_MANY_EVENTS",
            "message": (
                f"창당 최대 사건 수({settings.builder_max_events_per_window}개)를 초과했습니다."
            ),
            "status": win_row.status,
            "attempts": win_row.attempts,
        }

    ev_rows = db.scalars(
        select(Evidence).where(
            Evidence.project_id == project_id,
            Evidence.id.in_(list(win_row.evidence_ids_json)),
        )
    ).all()
    ev_by_locator = {ev.locator: ev for ev in ev_rows}
    allowed_locators = set(win_row.locator_list)
    # TC-50 defense: a message already extracted through another SUBMITTED window is never
    # extracted again (covers windows issued before the overlap fix).
    already_submitted_ids = _submitted_locator_owner(
        db, project_id=project_id, exclude_window_id=win_row.id
    )

    accepted_ids: list[str] = []
    rejected_items: list[dict[str, Any]] = []

    for idx, item in enumerate(events):
        if not isinstance(item, dict):
            rejected_items.append({"index": idx, "reason": "INVALID_EVENT_OBJECT"})
            continue

        locator = str(item.get("locator") or "").strip()
        if locator not in allowed_locators or locator not in ev_by_locator:
            rejected_items.append(
                {"index": idx, "locator": locator, "reason": "LOCATOR_OUTSIDE_WINDOW"}
            )
            continue

        ev = ev_by_locator[locator]
        if ev.id in already_submitted_ids:
            rejected_items.append(
                {"index": idx, "locator": locator, "reason": "LOCATOR_ALREADY_SUBMITTED"}
            )
            continue
        quote = str(item.get("quote") or "")
        quote_res = check_quote_in_excerpt(
            evidence_id=ev.id,
            quote=quote,
            stored_excerpt=ev.safe_excerpt or "",
            min_chars=settings.quote_min_chars,
            max_chars=settings.quote_max_chars,
        )
        if not quote_res["matched"]:
            rejected_items.append(
                {
                    "index": idx,
                    "locator": locator,
                    "reason": quote_res["reason"] or "QUOTE_MISMATCH",
                }
            )
            continue

        actor = str(item.get("actor") or "").strip()
        action = str(item.get("action") or "").strip()
        raw_summary = str(item.get("summary") or "").strip()
        # TC-55: same validation function as the local / server LLM / seed paths.
        passed, reason = validate_event_against_evidence(
            actor=actor,
            action=action,
            summary=raw_summary,
            speaker_role=ev.speaker_role,
            summary_max_chars=settings.builder_event_summary_max_chars,
        )
        if not passed:
            rejected_items.append({"index": idx, "locator": locator, "reason": reason})
            continue

        # S1: Ignore any verification_status submitted by the builder; server computes it later.
        event_id = uuid.uuid4().hex[:16]
        db.add(
            DevelopmentEvent(
                id=event_id,
                project_id=project_id,
                actor=actor,
                action=action,
                summary=mask_sensitive_text(raw_summary),
                source_origin="builder_agent",
                window_id=win_row.id,
                quote_text=mask_sensitive_text(quote)[: settings.quote_max_chars],
                attempt_count=win_row.attempts,
            )
        )
        db.flush()
        db.add(
            EventEvidence(
                project_id=project_id,
                event_id=event_id,
                evidence_id=ev.id,
                relation_status="supports",
            )
        )
        accepted_ids.append(event_id)

    win_row.rejected_count += len(rejected_items)
    if accepted_ids:
        win_row.status = "SUBMITTED"
        win_row.submitted_at = datetime.now(UTC)
    elif not events and not rejected_items:
        win_row.status = "SUBMITTED_EMPTY"
        win_row.submitted_at = datetime.now(UTC)
    elif win_row.attempts >= settings.builder_window_max_attempts:
        win_row.status = "EXHAUSTED"

    db.commit()
    if win_row.status in {"SUBMITTED", "SUBMITTED_EMPTY", "EXHAUSTED"}:
        WINDOW_DELIVERY.forget(win_row.id)
    return cap_tool_response(
        {
            "project_id": project_id,
            "window_id": win_row.id,
            "status": win_row.status,
            "attempts": win_row.attempts,
            "max_attempts": settings.builder_window_max_attempts,
            "accepted_count": len(accepted_ids),
            "rejected_count": len(rejected_items),
            "rejected_items": rejected_items,
            "accepted_event_ids": accepted_ids,
        },
        max_chars=settings.mcp_max_response_chars,
    )


def finalize_builder_extraction_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    project_token: str | None = None,
    goal: str = "대화 로그 기반 개발 의사결정·사건 조사",
) -> dict[str, Any]:
    """Finalize builder extraction: derive decisions, verify semantics, report unsubmitted."""
    proj = resolve_accessible_project(db, project_id, project_token)
    if proj is None:
        return {
            "accepted": False,
            "error": "PROJECT_NOT_FOUND",
            "message": "프로젝트를 찾을 수 없습니다.",
        }
    if proj.visibility != "private":
        return {
            "accepted": False,
            "error": "PRIVATE_PROJECT_ONLY",
            "message": "비공개 로그 프로젝트에서만 사용할 수 있습니다.",
        }
    if not resolve_project_consent(proj).allows_builder_processing:
        return {
            "accepted": False,
            "error": "CONSENT_REQUIRED",
            "message": "빌더 처리 동의(consent_to_builder_processing)가 필요합니다.",
        }
    if not project_has_verified_log(db, project_id):
        return {
            "accepted": False,
            "error": "LOG_REQUIRED",
            "message": (
                "역할 분석을 실행하려면 검증된 대화 로그가 필요합니다. "
                "먼저 submit_session_log로 로그를 제출하세요."
            ),
        }

    _exhaust_capped_issued_windows(
        db, project_id=project_id, max_attempts=settings.builder_window_max_attempts
    )
    default_goal = "대화 로그 기반 개발 의사결정·사건 조사"
    clean_goal = mask_sensitive_text((goal or "").strip())[:300] or default_goal
    submitted_windows = db.scalars(
        select(ExtractionWindow).where(
            ExtractionWindow.project_id == project_id,
            ExtractionWindow.status == "SUBMITTED",
        )
    ).all()
    empty_submitted_windows = db.scalars(
        select(ExtractionWindow).where(
            ExtractionWindow.project_id == project_id,
            ExtractionWindow.status == "SUBMITTED_EMPTY",
        )
    ).all()
    if not submitted_windows and not empty_submitted_windows:
        return {
            "accepted": False,
            "error": "NO_SUBMITTED_WINDOWS",
            "message": (
                "제출 완료된 추출 창이 없습니다. "
                "먼저 get_log_window와 submit_extracted_events를 실행하세요."
            ),
        }

    # TC-51 (1): only windows not yet folded into a finalize run count as "new". Finalize marks
    # every message of the windows it consumes (analyzed_run_id), so a window is pending when
    # any of its messages is still unmarked. No schema change is needed for this criterion.
    candidate_ev_ids = {
        eid
        for w in (*submitted_windows, *empty_submitted_windows)
        for eid in (w.evidence_ids_json or [])
    }
    pending_ev_ids = (
        set(
            db.scalars(
                select(Evidence.id).where(
                    Evidence.project_id == project_id,
                    Evidence.id.in_(list(candidate_ev_ids)),
                    Evidence.analyzed_run_id.is_(None),
                )
            ).all()
        )
        if candidate_ev_ids
        else set()
    )

    def _pending(win: ExtractionWindow) -> bool:
        return bool(pending_ev_ids.intersection(win.evidence_ids_json or []))

    previous_run = db.scalar(
        select(AgentRun)
        .where(AgentRun.project_id == project_id, AgentRun.mode == "builder_extraction")
        .order_by(AgentRun.created_at.desc(), AgentRun.id.desc())
        .limit(1)
    )
    new_submitted = [w for w in submitted_windows if _pending(w)]
    new_empty = [w for w in empty_submitted_windows if _pending(w)]
    if not new_submitted and not new_empty:
        if previous_run is not None:
            return _reused_finalize_response(
                db, settings, project_id=project_id, run=previous_run
            )
        # No earlier builder run recorded: treat every submitted window as this run's input.
        new_submitted, new_empty = list(submitted_windows), list(empty_submitted_windows)
    submitted_windows, empty_submitted_windows = new_submitted, new_empty

    run_id = uuid.uuid4().hex[:16]
    db.add(
        AgentRun(
            id=run_id,
            project_id=project_id,
            mode="builder_extraction",
            goal=clean_goal,
            baseline_commit=proj.baseline_commit,
            state="completed",
            budget={"max_iterations": 1, "max_tool_calls": 0},
            counters={
                "submitted_windows": len(submitted_windows),
                "empty_submitted_windows": len(empty_submitted_windows),
            },
            termination_reason="completed",
            model_version="builder-agent",
            prompt_version=RUBRIC_VERSION,
        )
    )
    db.flush()

    submitted_ev_ids: list[str] = []
    submitted_win_ids: list[str] = []
    for win in submitted_windows:
        submitted_win_ids.append(win.id)
        submitted_ev_ids.extend(win.evidence_ids_json)
    empty_ev_ids: list[str] = []
    for win in empty_submitted_windows:
        empty_ev_ids.extend(win.evidence_ids_json)
    all_done_ev_ids = list(dict.fromkeys([*submitted_ev_ids, *empty_ev_ids]))

    if all_done_ev_ids:
        db.execute(
            update(Evidence)
            .where(
                Evidence.project_id == project_id,
                Evidence.id.in_(all_done_ev_ids),
                Evidence.analyzed_run_id.is_(None),
            )
            .values(analyzed_run_id=run_id)
        )
        db.flush()

    decision_ids = rederive_project_decisions(db, project_id=project_id, goal=clean_goal)

    # TC-26 run-unit rule: the summary claim covers only the events of this run's new windows.
    builder_events = db.scalars(
        select(DevelopmentEvent).where(
            DevelopmentEvent.project_id == project_id,
            DevelopmentEvent.window_id.in_(submitted_win_ids),
        )
    ).all()
    link_facts = collect_event_link_facts(
        db, project_id=project_id, event_ids=[e.id for e in builder_events]
    )
    locators_by_event = link_facts.locators_by_event

    # TC-51 (2): code evidence counts only when linked to the summarized events, not when any
    # git_code Source exists in the project (e.g. created by an earlier TC-33 cross-check).
    has_code_source = link_facts.has_code_evidence

    extracted_for_sem: list[ExtractedEvent] = []
    all_locators: list[str] = []
    for bev in builder_events:
        locs = locators_by_event.get(bev.id, [])
        all_locators.extend(locs)
        extracted_for_sem.append(
            ExtractedEvent(
                actor=bev.actor,  # type: ignore[arg-type]
                action=bev.action,  # type: ignore[arg-type]
                summary=bev.summary,
                evidence_locators=locs or ["unlinked"],
            )
        )

    # TC-34 (5) / TC-49: IMPLEMENT/VERIFY lift the UNDETERMINED cap only with a matching tool
    # kind on the cited message or code evidence linked to these events (TC-51 (2));
    # CORROBORATED needs linked source groups.
    has_code_or_tool = compute_has_code_or_tool_evidence(
        builder_events,
        link_facts=link_facts,
        has_code_source=has_code_source,
    )
    verification = verify_claim_semantics(
        events=extracted_for_sem,
        has_code_or_test_evidence=has_code_or_tool,
        source_groups=link_facts.source_groups,
    )

    claim_id = uuid.uuid4().hex[:16]
    db.add(
        Claim(
            id=claim_id,
            project_id=project_id,
            statement=clean_goal,
            verification_status=verification.verification_status,
            uncertainty_reason=verification.uncertainty_reason,
            created_run_id=run_id,
            claim_kind="summary",
        )
    )
    db.flush()
    linked_claim_ev = resolve_verified_claim_evidence(
        db,
        project_id=project_id,
        baseline_commit=proj.baseline_commit,
        verification_status=verification.verification_status,
        evidence_locators=all_locators,
    )
    for ev_id in linked_claim_ev:
        db.add(
            ClaimEvidence(
                project_id=project_id,
                claim_id=claim_id,
                evidence_id=ev_id,
                relation_status="supports",
            )
        )
    summary_claim = db.get(Claim, claim_id)
    if summary_claim is not None:
        reconcile_status_with_linked_groups(
            summary_claim,
            linked_groups=claim_source_groups(
                db, project_id=project_id, evidence_ids=linked_claim_ev
            ),
        )

    repo_root, allowed_scope = resolve_crosscheck_repo_context(db, settings, proj)
    decision_claim_ids = generate_decision_claims(
        db,
        project_id=project_id,
        baseline_commit=proj.baseline_commit,
        run_id=run_id,
        decision_ids=decision_ids,
        repo_root=repo_root,
        allowed_scope=allowed_scope,
        commit_range=settings.crosscheck_commit_range,
    )

    remaining_window_count = _count_remaining_windows(db, project_id=project_id)
    exhausted_win_cnt, exhausted_msg_cnt = _count_exhausted_windows_and_messages(
        db, project_id=project_id
    )
    ev_counts = count_project_evidence_analysis(db, project_id)
    run_row = db.get(AgentRun, run_id)
    if run_row is not None:
        run_row.counters = {
            **(run_row.counters or {}),
            "empty_submitted_messages": len(set(empty_ev_ids)),
            "event_count": len(builder_events),
            "decision_count": len(decision_ids),
            "decision_claim_count": len(decision_claim_ids),
        }
    db.commit()
    job_id = (
        _ensure_finalize_job(
            db,
            project_id=project_id,
            run=run_row,
            summary={
                "submitted_windows": len(submitted_windows),
                "event_count": len(builder_events),
                "decision_count": len(decision_ids),
                "decision_claim_count": len(decision_claim_ids),
            },
        )
        if run_row is not None
        else None
    )

    return cap_tool_response(
        {
            "accepted": True,
            "reused": False,
            "job_id": job_id,
            "mode": "finalize_builder_extraction",
            "project_id": project_id,
            "run_id": run_id,
            "status": "COMPLETED",
            "status_label": "완료",
            "submitted_windows": len(submitted_windows),
            "empty_submitted_windows": len(empty_submitted_windows),
            "empty_submitted_messages": len(set(empty_ev_ids)),
            "empty_submitted_label": "사건 없음으로 제출",
            "unsubmitted_windows": remaining_window_count,
            "exhausted_windows": exhausted_win_cnt,
            "exhausted_messages": exhausted_msg_cnt,
            "unanalyzed_exhausted_label": "미분석(시도 소진)",
            **ev_counts,
            "event_count": len(builder_events),
            "decision_count": len(decision_ids),
            "decision_claim_count": len(decision_claim_ids),
            "claim_id": claim_id,
            "verification_status": (
                summary_claim.verification_status
                if summary_claim is not None
                else verification.verification_status
            ),
            "uncertainty_reason": (
                summary_claim.uncertainty_reason
                if summary_claim is not None
                else verification.uncertainty_reason
            ),
        },
        max_chars=settings.mcp_max_response_chars,
    )
