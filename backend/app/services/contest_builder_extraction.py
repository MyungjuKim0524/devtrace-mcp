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
)
from app.domain.source_kinds import GIT_CODE_KINDS
from app.security.masking import mask_sensitive_text
from app.services.contest_mcp_tools import resolve_accessible_project
from app.services.contest_repo_b import resolve_private_project_repo_context
from app.services.evidence_verifier import resolve_verified_claim_evidence
from app.services.quote_grounding import check_quote_in_excerpt
from app.services.run_persistence import (
    build_unanalyzed_locator_windows,
    compute_has_code_or_tool_evidence,
    count_project_evidence_analysis,
    generate_decision_claims,
    rederive_project_decisions,
)
from app.tools.contest_mcp_common import cap_tool_response, paginate_items

RUBRIC_VERSION = "extract_events.v1"
_VALID_ACTORS = {"HUMAN_INTERFACE", "AI", "OTHER", "UNKNOWN"}
_VALID_ACTIONS = {
    "REQUEST",
    "CONSTRAIN",
    "PROPOSE",
    "COMPARE",
    "CHALLENGE",
    "DECIDE",
    "APPROVE",
    "REJECT",
    "IMPLEMENT",
    "VERIFY",
    "REVISE",
}
_SPEAKER_TO_ACTOR = {
    "user": "HUMAN_INTERFACE",
    "assistant": "AI",
    "unknown": "UNKNOWN",
}

_EXTRACTION_RUBRIC = (
    "각 사건은 창에 포함된 locator와 원문 인용(quote)을 반드시 포함해야 합니다. "
    "actor는 메시지 speaker_role과 일치해야 합니다(user->HUMAN_INTERFACE, "
    "assistant->AI, unknown->UNKNOWN). action은 REQUEST, CONSTRAIN, PROPOSE, "
    "COMPARE, CHALLENGE, DECIDE, APPROVE, REJECT, IMPLEMENT, VERIFY, REVISE 중 하나입니다. "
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


def _excluded_window_evidence_ids(db: Session, *, project_id: str) -> set[str]:
    """Return evidence IDs already bound to SUBMITTED, SUBMITTED_EMPTY, or EXHAUSTED windows."""
    rows = db.scalars(
        select(ExtractionWindow).where(
            ExtractionWindow.project_id == project_id,
            ExtractionWindow.status.in_(["SUBMITTED", "SUBMITTED_EMPTY", "EXHAUSTED"]),
        )
    ).all()
    return {eid for w in rows for eid in (w.evidence_ids_json or [])}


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


    # Removed duplicate compute_has_code_or_tool_evidence (imported from run_persistence).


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

    _exhaust_capped_issued_windows(
        db, project_id=project_id, max_attempts=settings.builder_window_max_attempts
    )
    excluded_ids = _excluded_window_evidence_ids(db, project_id=project_id)
    windows = build_unanalyzed_locator_windows(
        db, project_id=project_id, exclude_evidence_ids=excluded_ids
    )
    if not windows:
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

    target_win = windows[0]
    ev_rows = db.scalars(
        select(Evidence)
        .where(Evidence.project_id == project_id, Evidence.id.in_(target_win.evidence_ids))
        .order_by(Evidence.seq.asc(), Evidence.id.asc())
    ).all()
    ordered_ids = [ev.id for ev in ev_rows]
    ordered_locators = [ev.locator for ev in ev_rows]

    existing = db.scalars(
        select(ExtractionWindow)
        .where(
            ExtractionWindow.project_id == project_id,
            ExtractionWindow.status == "ISSUED",
        )
        .order_by(ExtractionWindow.issued_at.desc())
    ).all()
    win_row = next((w for w in existing if list(w.evidence_ids_json) == ordered_ids), None)
    if win_row is None:
        win_row = ExtractionWindow(
            id=f"win-{secrets.token_hex(8)}",
            project_id=project_id,
            status="ISSUED",
            locator_list=ordered_locators,
            evidence_ids_json=ordered_ids,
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
    return cap_tool_response(
        {
            "project_id": project_id,
            "window_id": win_row.id,
            "status": win_row.status,
            "rubric_version": win_row.rubric_version,
            "extraction_rubric": _EXTRACTION_RUBRIC,
            "attempts": win_row.attempts,
            "max_attempts": settings.builder_window_max_attempts,
            "remaining_windows": len(windows),
            "total_messages_in_window": len(items),
            "items": page["items"],
            "next_cursor": page["next_cursor"],
        },
        max_chars=settings.mcp_max_response_chars,
    )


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
        expected_actor = _SPEAKER_TO_ACTOR.get(ev.speaker_role, "UNKNOWN")
        if actor not in _VALID_ACTORS or actor != expected_actor:
            rejected_items.append(
                {
                    "index": idx,
                    "locator": locator,
                    "reason": f"ACTOR_SPEAKER_MISMATCH(expected={expected_actor})",
                }
            )
            continue

        action = str(item.get("action") or "").strip()
        if action not in _VALID_ACTIONS:
            rejected_items.append({"index": idx, "locator": locator, "reason": "INVALID_ACTION"})
            continue

        raw_summary = str(item.get("summary") or "").strip()
        if not raw_summary or len(raw_summary) > settings.builder_event_summary_max_chars:
            rejected_items.append({"index": idx, "locator": locator, "reason": "INVALID_SUMMARY"})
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

    builder_events = db.scalars(
        select(DevelopmentEvent).where(
            DevelopmentEvent.project_id == project_id,
            DevelopmentEvent.window_id.in_(submitted_win_ids),
        )
    ).all()
    ev_links = db.execute(
        select(
            EventEvidence.event_id,
            Evidence.locator,
            Evidence.tool_names_json,
            Evidence.source_id,
        )
        .join(
            Evidence,
            (EventEvidence.project_id == Evidence.project_id)
            & (EventEvidence.evidence_id == Evidence.id),
        )
        .where(
            EventEvidence.project_id == project_id,
            EventEvidence.event_id.in_([e.id for e in builder_events]),
        )
    ).all()

    locators_by_event: dict[str, list[str]] = {}
    has_tool_by_event: dict[str, bool] = {}
    for eid, loc, tools, _sid in ev_links:
        locators_by_event.setdefault(eid, []).append(loc)
        if tools:
            has_tool_by_event[eid] = True

    from app.db.models import Source

    has_code_source = (
        db.scalar(
            select(Source.id)
            .where(Source.project_id == project_id, Source.kind.in_(GIT_CODE_KINDS))
            .limit(1)
        )
        is not None
    )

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

    # TC-34 (5): IMPLEMENT/VERIFY without tool-call message or code evidence -> UNDETERMINED
    has_code_or_tool = compute_has_code_or_tool_evidence(
        builder_events,
        has_tool_by_event=has_tool_by_event,
        has_code_source=has_code_source,
    )
    verification = verify_claim_semantics(
        events=extracted_for_sem,
        has_code_or_test_evidence=has_code_or_tool,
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

    repo_root, allowed_scope = resolve_private_project_repo_context(db, settings, proj)
    decision_claim_ids = generate_decision_claims(
        db,
        project_id=project_id,
        baseline_commit=proj.baseline_commit,
        run_id=run_id,
        decision_ids=decision_ids,
        repo_root=repo_root,
        allowed_scope=allowed_scope,
    )

    excluded_ids = _excluded_window_evidence_ids(db, project_id=project_id)
    remaining_windows = build_unanalyzed_locator_windows(
        db, project_id=project_id, exclude_evidence_ids=excluded_ids
    )
    exhausted_win_cnt, exhausted_msg_cnt = _count_exhausted_windows_and_messages(
        db, project_id=project_id
    )
    ev_counts = count_project_evidence_analysis(db, project_id)
    db.commit()

    return cap_tool_response(
        {
            "accepted": True,
            "mode": "finalize_builder_extraction",
            "project_id": project_id,
            "run_id": run_id,
            "status": "COMPLETED",
            "status_label": "완료",
            "submitted_windows": len(submitted_windows),
            "empty_submitted_windows": len(empty_submitted_windows),
            "empty_submitted_messages": len(set(empty_ev_ids)),
            "empty_submitted_label": "사건 없음으로 제출",
            "unsubmitted_windows": len(remaining_windows),
            "exhausted_windows": exhausted_win_cnt,
            "exhausted_messages": exhausted_msg_cnt,
            "unanalyzed_exhausted_label": "미분석(시도 소진)",
            **ev_counts,
            "event_count": len(builder_events),
            "decision_count": len(decision_ids),
            "decision_claim_count": len(decision_claim_ids),
            "claim_id": claim_id,
            "verification_status": verification.verification_status,
            "uncertainty_reason": verification.uncertainty_reason,
        },
        max_chars=settings.mcp_max_response_chars,
    )
