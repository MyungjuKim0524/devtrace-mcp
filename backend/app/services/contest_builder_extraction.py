"""Builder-side blind log window issuance and extraction validation (TC-34, ADR-022)."""

from __future__ import annotations

import hashlib
import json
import secrets
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import case, func, select, update
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import (
    AgentRun,
    Claim,
    DevelopmentEvent,
    EventEvidence,
    Evidence,
    ExtractionWindow,
    InvestigationJob,
    Review,
    Source,
)
from app.domain.capabilities import project_has_verified_log
from app.domain.consent import resolve_project_consent
from app.domain.source_kinds import CONVERSATION_LOG_KINDS
from app.security.masking import mask_sensitive_text
from app.services.contest_mcp_tools import resolve_accessible_project
from app.services.contest_repo_b import resolve_private_repo_link_status
from app.services.event_validation import validate_event_against_evidence
from app.services.quote_grounding import check_quote_in_excerpt
from app.services.repo_context import resolve_crosscheck_repo_context
from app.services.run_persistence import (
    build_unanalyzed_locator_windows,
    count_project_evidence_analysis,
    generate_decision_claims,
    rederive_project_decisions,
)
from app.services.window_delivery import WINDOW_DELIVERY
from app.tools.contest_mcp_common import cap_tool_response, encode_cursor, paginate_items

RUBRIC_VERSION = "extract_events.v1"
FINALIZE_RULES_VERSION = "extract_events.v1+pr2.1"
SUMMARY_UNCERTAINTY_REASON = (
    "조사 목표는 분석 범위를 나타냅니다. 사실 판정은 결정별 근거를 확인하세요."
)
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
    "APPROVE, REJECT, IMPLEMENT, VERIFY, REVISE는 대상 결정 사건을 "
    "target_decision_event_id 또는 target_decision_locator"
    "(같은 배치는 client_ref/target_decision_ref)로 항상 명시합니다"
    "(target_link_quote는 선택, 미명시 시 연결 상태 UNDETERMINED 또는 미연결). "
    "결정 뒤 사용자의 테스트 실행·재실행 요청은 REQUEST가 아니라 VERIFY(요약에 '요청')로 "
    "제출하고 빠뜨리지 않습니다. "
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


def _submitted_locator_owner(db: Session, *, project_id: str, exclude_window_id: str) -> set[str]:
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


def _count_exhausted_windows_and_messages(db: Session, *, project_id: str) -> tuple[int, int]:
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
    return job_id


def _build_finalize_snapshot(
    *,
    submitted_windows: list[ExtractionWindow],
    empty_submitted_windows: list[ExtractionWindow],
    repo_ready: bool,
    baseline_commit: str,
    allowed_scope: list[str],
    goal: str,
    commit_range: int,
) -> dict[str, Any]:
    win_ids = sorted({w.id for w in (*submitted_windows, *empty_submitted_windows)})
    ev_ids = sorted(
        {
            eid
            for w in (*submitted_windows, *empty_submitted_windows)
            for eid in (w.evidence_ids_json or [])
        }
    )
    return {
        "window_ids_hash": hashlib.sha256(json.dumps(win_ids).encode("utf-8")).hexdigest(),
        "log_evidence_ids_hash": hashlib.sha256(json.dumps(ev_ids).encode("utf-8")).hexdigest(),
        "repo_ready": repo_ready,
        "baseline_commit": baseline_commit,
        "allowed_scope": list(allowed_scope),
        "goal": goal,
        "commit_range": commit_range,
        "rules_version": FINALIZE_RULES_VERSION,
    }


def _snapshot_matches(
    previous_run: AgentRun, current_snapshot: dict[str, Any], *, compare_windows: bool = True
) -> bool:
    prev_snap = (previous_run.counters or {}).get("snapshot")
    if not isinstance(prev_snap, dict):
        return False
    window_keys = {"window_ids_hash", "log_evidence_ids_hash"}
    return all(
        prev_snap.get(key) == value
        for key, value in current_snapshot.items()
        if compare_windows or key not in window_keys
    )


def _git_crosscheck_fields(*, repo_ready: bool, repo_link_status: str) -> tuple[str, str | None]:
    if repo_ready:
        return "COMPLETED", None
    if repo_link_status in {"PENDING", "RUNNING"}:
        return (
            "PENDING_REPO_CLONE",
            "저장소 복제 대기 중이므로 로그 기반 결과를 먼저 반환했습니다. "
            "복제 완료 후 동일 로그로 finalize를 다시 호출하면 Git 교차 확인이 실행됩니다.",
        )
    if repo_link_status == "FAILED":
        return "UNAVAILABLE", "연결된 저장소 복제에 실패하여 로그 기반 결과만 반환했습니다."
    return (
        "NOT_LINKED",
        "저장소를 연결하지 않아 Git 교차 확인을 하지 않았습니다(오류 아님). "
        "결과는 대화 로그만으로 판정했습니다.",
    )


def _replace_unreviewed_summary_claims(db: Session, *, project_id: str) -> None:
    """Delete unreviewed summary claims during snapshot recomputation, preserving reviewed ones."""
    old_summaries = db.scalars(
        select(Claim).where(Claim.project_id == project_id, Claim.claim_kind == "summary")
    ).all()
    if not old_summaries:
        return
    reviewed_ids = set(
        db.scalars(
            select(Review.claim_id).where(
                Review.project_id == project_id, Review.claim_id.is_not(None)
            )
        ).all()
    )
    for clm in old_summaries:
        if clm.id not in reviewed_ids:
            db.delete(clm)
    db.flush()


def _reused_finalize_response(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    run: AgentRun,
    baseline_commit: str,
    repo_link_status: str,
    repo_ready: bool,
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
    crosscheck_status, crosscheck_notice = _git_crosscheck_fields(
        repo_ready=repo_ready, repo_link_status=repo_link_status
    )
    job_id = _ensure_finalize_job(
        db,
        project_id=project_id,
        run=run,
        summary={
            "submitted_windows": int(counters.get("submitted_windows", 0)),
            "event_count": int(counters.get("event_count", 0)),
            "decision_count": int(counters.get("decision_count", 0)),
            "decision_claim_count": int(counters.get("decision_claim_count", decision_claim_count)),
        },
    )
    db.commit()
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
            "baseline_commit": baseline_commit,
            "repo_link_status": repo_link_status,
            "git_crosscheck_status": crosscheck_status,
            **({"git_crosscheck_notice": crosscheck_notice} if crosscheck_notice else {}),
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
            "decision_claim_count": int(counters.get("decision_claim_count", decision_claim_count)),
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
    prepare_response: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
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
    response = {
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
    }
    if prepare_response is not None:
        response = prepare_response(response)
    response = cap_tool_response(response, max_chars=settings.mcp_max_response_chars)
    # ADR-027: remember only what actually reached the client (after the response cap).
    delivered = response.get("items")
    if isinstance(delivered, list):
        WINDOW_DELIVERY.record(
            win_row.id,
            (it.get("evidence_id") for it in delivered if isinstance(it, dict)),
        )
    return response


_DECISION_TARGET_ACTIONS = frozenset({"APPROVE", "REJECT", "IMPLEMENT", "VERIFY", "REVISE"})


_TARGET_REFERENCE_FIELDS = (
    "client_ref",
    "target_decision_event_id",
    "target_decision_locator",
    "target_decision_ref",
    "target_link_locator",
)


def _submission_fingerprint(events: list[dict[str, Any]]) -> str | None:
    if any(not isinstance(event, dict) for event in events):
        return None
    # Preserve batch order: a client_ref can only point to an earlier decision in the batch.
    payload = json.dumps(events, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical_submitted_events(
    events: list[dict[str, Any]], *, quote_max_chars: int
) -> list[tuple[str, str, str, str, str, str]]:
    items: list[tuple[str, str, str, str, str, str]] = []
    for item in events:
        if not isinstance(item, dict):
            return []
        locator = str(item.get("locator") or "").strip()
        actor = str(item.get("actor") or "").strip()
        action = str(item.get("action") or "").strip()
        summary = mask_sensitive_text(str(item.get("summary") or "").strip())
        quote = mask_sensitive_text(str(item.get("quote") or ""))[:quote_max_chars]
        link_quote = mask_sensitive_text(
            str(item.get("target_link_quote") or item.get("link_quote") or "").strip()
        )[:quote_max_chars]
        items.append((locator, actor, action, summary, quote, link_quote))
    return sorted(items)


def _load_window_submitted_events(
    db: Session, *, project_id: str, window: ExtractionWindow
) -> tuple[list[str], list[tuple[str, str, str, str, str, str]], bool]:
    rows = db.execute(
        select(DevelopmentEvent, Evidence.locator)
        .join(
            EventEvidence,
            (EventEvidence.project_id == DevelopmentEvent.project_id)
            & (EventEvidence.event_id == DevelopmentEvent.id),
        )
        .join(
            Evidence,
            (Evidence.project_id == EventEvidence.project_id)
            & (Evidence.id == EventEvidence.evidence_id),
        )
        .where(
            DevelopmentEvent.project_id == project_id,
            DevelopmentEvent.window_id == window.id,
            Evidence.id.in_(window.evidence_ids_json or []),
        )
        .order_by(DevelopmentEvent.batch_index.asc().nulls_last(), DevelopmentEvent.id.asc())
    ).all()
    event_ids = list(dict.fromkeys(ev.id for ev, _ in rows))
    canonical = sorted(
        (
            loc,
            ev.actor,
            ev.action,
            ev.summary,
            ev.quote_text or "",
            ev.target_link_quote or "",
        )
        for ev, loc in rows
    )
    has_target = any(ev.target_decision_event_id for ev, _ in rows)
    return event_ids, canonical, has_target


def _handle_completed_window_resubmit(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    win_row: ExtractionWindow,
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    if win_row.status == "SUBMITTED_EMPTY" and len(events) == 0:
        return cap_tool_response(
            {
                "project_id": project_id,
                "window_id": win_row.id,
                "status": win_row.status,
                "attempts": win_row.attempts,
                "max_attempts": settings.builder_window_max_attempts,
                "accepted_count": 0,
                "rejected_count": 0,
                "rejected_items": [],
                "accepted_event_ids": [],
                "idempotent_replay": True,
            },
            max_chars=settings.mcp_max_response_chars,
        )
    if win_row.status == "SUBMITTED" and len(events) > 0:
        existing_ids, stored_canonical, stored_has_target = _load_window_submitted_events(
            db, project_id=project_id, window=win_row
        )
        incoming_canonical = _canonical_submitted_events(
            events, quote_max_chars=settings.quote_max_chars
        )
        if win_row.submission_fingerprint is not None:
            is_replay = _submission_fingerprint(events) == win_row.submission_fingerprint
        else:
            # Legacy rows can prove equality only for the fields persisted in their events.
            has_target_references = any(
                isinstance(item, dict) and any(item.get(key) for key in _TARGET_REFERENCE_FIELDS)
                for item in events
            )
            is_replay = (
                bool(incoming_canonical)
                and incoming_canonical == stored_canonical
                and not has_target_references
                and not stored_has_target
            )
        if is_replay:
            return cap_tool_response(
                {
                    "project_id": project_id,
                    "window_id": win_row.id,
                    "status": win_row.status,
                    "attempts": win_row.attempts,
                    "max_attempts": settings.builder_window_max_attempts,
                    "accepted_count": len(existing_ids),
                    "rejected_count": 0,
                    "rejected_items": [],
                    "accepted_event_ids": existing_ids,
                    "idempotent_replay": True,
                },
                max_chars=settings.mcp_max_response_chars,
            )
    return {
        "error": "WINDOW_ALREADY_SUBMITTED",
        "message": "이미 제출 완료된 창은 덮어쓸 수 없습니다(추가 전용).",
    }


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
        return _handle_completed_window_resubmit(
            db, settings, project_id=project_id, win_row=win_row, events=events
        )
    if win_row.status == "EXHAUSTED" or win_row.attempts >= settings.builder_window_max_attempts:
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

    if len(events) > settings.builder_max_events_per_window:
        res = db.execute(
            update(ExtractionWindow)
            .where(
                ExtractionWindow.project_id == project_id,
                ExtractionWindow.id == win_row.id,
                ExtractionWindow.status == "ISSUED",
                ExtractionWindow.attempts < settings.builder_window_max_attempts,
            )
            .values(
                attempts=ExtractionWindow.attempts + 1,
                status=case(
                    (
                        ExtractionWindow.attempts + 1 >= settings.builder_window_max_attempts,
                        "EXHAUSTED",
                    ),
                    else_="ISSUED",
                ),
            )
        )
        if res.rowcount != 1:
            db.rollback()
            db.refresh(win_row)
            if win_row.status in {"SUBMITTED", "SUBMITTED_EMPTY"}:
                return _handle_completed_window_resubmit(
                    db, settings, project_id=project_id, win_row=win_row, events=events
                )
            return {
                "error": "MAX_WINDOW_ATTEMPTS_EXCEEDED",
                "message": (
                    f"창별 최대 제출 시도 수({settings.builder_window_max_attempts}회)를 "
                    "초과했습니다."
                ),
            }
        db.commit()
        db.refresh(win_row)
        if win_row.status == "EXHAUSTED":
            WINDOW_DELIVERY.forget(win_row.id)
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

    # PR1 (1.2): Validate the entire batch in memory BEFORE any DB write so mixed
    # valid/rejected batches never persist partial events or close the window.
    # PR2 (2.1): Pre-allocate event IDs and validate explicit target_decision_* references.
    valid_entries: list[
        tuple[str, Evidence, str, str, str, str, str | None, str | None, str | None]
    ] = []
    rejected_items: list[dict[str, Any]] = []

    # Pre-load existing project decisions & their log seq for cross-window target resolution.
    db_event_seq_rows = db.execute(
        select(EventEvidence.event_id, func.min(Evidence.seq))
        .join(
            Evidence,
            (EventEvidence.project_id == Evidence.project_id)
            & (EventEvidence.evidence_id == Evidence.id),
        )
        .join(
            Source,
            (Evidence.project_id == Source.project_id) & (Evidence.source_id == Source.id),
        )
        .where(
            EventEvidence.project_id == project_id,
            Source.kind.in_(CONVERSATION_LOG_KINDS),
        )
        .group_by(EventEvidence.event_id)
    ).all()
    db_seq_by_event: dict[str, int] = {
        eid: int(seq) for eid, seq in db_event_seq_rows if seq is not None
    }
    db_loc_rows = db.execute(
        select(DevelopmentEvent, Evidence.locator)
        .join(
            EventEvidence,
            (EventEvidence.project_id == DevelopmentEvent.project_id)
            & (EventEvidence.event_id == DevelopmentEvent.id),
        )
        .join(
            Evidence,
            (Evidence.project_id == EventEvidence.project_id)
            & (Evidence.id == EventEvidence.evidence_id),
        )
        .where(DevelopmentEvent.project_id == project_id)
    ).all()
    db_events_by_id: dict[str, DevelopmentEvent] = {}
    db_decisions_by_locator: dict[str, list[DevelopmentEvent]] = {}
    db_nondecisions_by_locator: dict[str, list[DevelopmentEvent]] = {}
    for dev_ev, dev_loc in db_loc_rows:
        db_events_by_id[dev_ev.id] = dev_ev
        if dev_ev.action in {"DECIDE", "REVISE"}:
            db_decisions_by_locator.setdefault(dev_loc, []).append(dev_ev)
        else:
            db_nondecisions_by_locator.setdefault(dev_loc, []).append(dev_ev)

    # Track same-batch decisions as we iterate in batch order.
    # (event_id, batch_idx, seq, action, locator, target_decision_event_id)
    batch_decisions_by_ref: dict[str, tuple[str, int, int, str, str, str | None]] = {}
    batch_decisions_by_locator: dict[str, list[tuple[str, int, int, str, str, str | None]]] = {}
    batch_nondecisions_by_locator: dict[str, list[int]] = {}
    batch_parent_by_id: dict[str, str | None] = {}
    seen_client_refs: set[str] = set()

    # Pre-index all decision items in the batch so forward references report TARGET_ORDER_INVALID.
    forward_decision_locs: dict[str, list[int]] = {}
    forward_decision_refs: dict[str, int] = {}
    for f_idx, f_item in enumerate(events):
        if isinstance(f_item, dict) and str(f_item.get("action") or "").strip() in {
            "DECIDE",
            "REVISE",
        }:
            f_loc = str(f_item.get("locator") or "").strip()
            if f_loc:
                forward_decision_locs.setdefault(f_loc, []).append(f_idx)
            f_ref = str(f_item.get("client_ref") or "").strip()
            if f_ref:
                forward_decision_refs.setdefault(f_ref, f_idx)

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

        client_ref = str(item.get("client_ref") or "").strip() or None
        if client_ref is not None:
            if len(client_ref) > 64:
                rejected_items.append(
                    {"index": idx, "locator": locator, "reason": "INVALID_CLIENT_REF"}
                )
                continue
            if client_ref in seen_client_refs:
                rejected_items.append(
                    {"index": idx, "locator": locator, "reason": "DUPLICATE_CLIENT_REF"}
                )
                continue
            seen_client_refs.add(client_ref)

        target_ev_id = str(item.get("target_decision_event_id") or "").strip() or None
        target_loc = str(item.get("target_decision_locator") or "").strip() or None
        target_ref = str(item.get("target_decision_ref") or "").strip() or None
        target_link_quote = (
            str(item.get("target_link_quote") or item.get("link_quote") or "").strip() or None
        )
        target_link_loc = str(item.get("target_link_locator") or "").strip() or None

        has_any_target = any(x is not None for x in (target_ev_id, target_loc, target_ref))
        if has_any_target and action not in _DECISION_TARGET_ACTIONS:
            rejected_items.append(
                {"index": idx, "locator": locator, "reason": "TARGET_NOT_ALLOWED_FOR_ACTION"}
            )
            continue
        if target_link_loc and (not has_any_target or not target_link_quote):
            rejected_items.append(
                {"index": idx, "locator": locator, "reason": "TARGET_LINK_QUOTE_REQUIRED"}
            )
            continue

        new_event_id = uuid.uuid4().hex[:16]
        resolved_target_id: str | None = None
        target_link_status: str | None = None
        target_err: str | None = None

        if has_any_target and action in _DECISION_TARGET_ACTIONS:
            candidates_by_source: list[tuple[str, int | None, int | None]] = []
            # 1) target_decision_event_id (DB earlier window)
            if target_ev_id is not None:
                db_row = db_events_by_id.get(target_ev_id)
                if db_row is None:
                    other_proj_row = db.get(DevelopmentEvent, target_ev_id)
                    if other_proj_row is not None and other_proj_row.project_id != project_id:
                        target_err = "CROSS_PROJECT_TARGET_FORBIDDEN"
                    else:
                        target_err = "TARGET_DECISION_NOT_FOUND"
                elif db_row.action not in {"DECIDE", "REVISE"}:
                    target_err = "TARGET_NOT_A_DECISION"
                else:
                    t_seq = db_seq_by_event.get(db_row.id)
                    if t_seq is None or t_seq >= ev.seq:
                        target_err = "TARGET_ORDER_INVALID"
                    else:
                        candidates_by_source.append((db_row.id, t_seq, None))

            # 2) target_decision_ref (same-batch client_ref)
            if target_err is None and target_ref is not None:
                ref_match = batch_decisions_by_ref.get(target_ref)
                if ref_match is None:
                    if (
                        target_ref in forward_decision_refs
                        and forward_decision_refs[target_ref] >= idx
                    ):
                        target_err = "TARGET_ORDER_INVALID"
                    else:
                        target_err = "TARGET_DECISION_NOT_FOUND"
                else:
                    r_id, r_idx, r_seq, _, _, _ = ref_match
                    if r_seq > ev.seq or r_idx >= idx:
                        target_err = "TARGET_ORDER_INVALID"
                    else:
                        candidates_by_source.append((r_id, r_seq, r_idx))

            # 3) target_decision_locator (same-batch or DB)
            if target_err is None and target_loc is not None:
                loc_matches: list[tuple[str, int | None, int | None]] = []
                for m_id, m_idx, m_seq, _, _, _ in batch_decisions_by_locator.get(target_loc, []):
                    loc_matches.append((m_id, m_seq, m_idx))
                for db_d in db_decisions_by_locator.get(target_loc, []):
                    loc_matches.append((db_d.id, db_seq_by_event.get(db_d.id), None))
                if not loc_matches:
                    if any(f_idx >= idx for f_idx in forward_decision_locs.get(target_loc, [])):
                        target_err = "TARGET_ORDER_INVALID"
                    elif (
                        target_loc in batch_nondecisions_by_locator
                        or target_loc in db_nondecisions_by_locator
                    ):
                        target_err = "TARGET_NOT_A_DECISION"
                    else:
                        target_err = "TARGET_DECISION_NOT_FOUND"
                else:
                    # Filter by order if multiple or check order
                    ordered_matches = [
                        (mid, mseq, midx)
                        for mid, mseq, midx in loc_matches
                        if (
                            mseq is not None
                            and (
                                mseq < ev.seq
                                or (mseq == ev.seq and midx is not None and midx < idx)
                            )
                        )
                    ]
                    if not ordered_matches:
                        target_err = "TARGET_ORDER_INVALID"
                    elif len(ordered_matches) > 1:
                        # Ambiguous unless another explicit ref narrowed it to 1
                        narrowed = [
                            m
                            for m in ordered_matches
                            if any(m[0] == c[0] for c in candidates_by_source)
                        ]
                        if len(narrowed) == 1:
                            candidates_by_source.append(narrowed[0])
                        elif not candidates_by_source:
                            target_err = "AMBIGUOUS_TARGET_REFERENCE"
                        else:
                            target_err = "CONFLICTING_TARGET_REFERENCE"
                    else:
                        candidates_by_source.append(ordered_matches[0])

            if target_err is None:
                distinct_ids = {c[0] for c in candidates_by_source}
                if len(distinct_ids) != 1:
                    target_err = "CONFLICTING_TARGET_REFERENCE"
                else:
                    resolved_target_id = next(iter(distinct_ids))
                    if resolved_target_id == new_event_id:
                        target_err = "TARGET_CYCLE_DETECTED"
                    elif action == "REVISE":
                        # Walk ancestor chain to guarantee no cycle
                        seen_chain = {new_event_id}
                        cur: str | None = resolved_target_id
                        while cur is not None:
                            if cur in seen_chain:
                                target_err = "TARGET_CYCLE_DETECTED"
                                break
                            seen_chain.add(cur)
                            if cur in batch_parent_by_id:
                                cur = batch_parent_by_id[cur]
                            elif cur in db_events_by_id:
                                cur = db_events_by_id[cur].target_decision_event_id
                            else:
                                cur = None

            if target_err is None and target_link_quote is not None:
                link_ev: Evidence | None = ev
                if target_link_loc is not None and target_link_loc != locator:
                    link_ev = db.scalar(
                        select(Evidence)
                        .join(
                            Source,
                            (Source.project_id == Evidence.project_id)
                            & (Source.id == Evidence.source_id),
                        )
                        .where(
                            Evidence.project_id == project_id,
                            Evidence.locator == target_link_loc,
                            Evidence.seq <= ev.seq,
                            Source.kind.in_(CONVERSATION_LOG_KINDS),
                        )
                    )
                    if link_ev is None:
                        target_err = "TARGET_LINK_LOCATOR_NOT_FOUND"
                if target_err is None and link_ev is not None:
                    lq_res = check_quote_in_excerpt(
                        evidence_id=link_ev.id,
                        quote=target_link_quote,
                        stored_excerpt=link_ev.safe_excerpt or "",
                        min_chars=settings.quote_min_chars,
                        max_chars=settings.quote_max_chars,
                    )
                    if not lq_res["matched"]:
                        target_err = lq_res["reason"] or "TARGET_LINK_QUOTE_MISMATCH"

            if target_err is not None:
                rejected_items.append({"index": idx, "locator": locator, "reason": target_err})
                continue
            target_link_status = "EXPLICIT"

        if action in {"DECIDE", "REVISE"}:
            entry_info = (new_event_id, idx, ev.seq, action, locator, resolved_target_id)
            if client_ref is not None:
                batch_decisions_by_ref[client_ref] = entry_info
            batch_decisions_by_locator.setdefault(locator, []).append(entry_info)
            batch_parent_by_id[new_event_id] = resolved_target_id
        else:
            batch_nondecisions_by_locator.setdefault(locator, []).append(idx)

        masked_link_quote = (
            mask_sensitive_text(target_link_quote)[: settings.quote_max_chars]
            if target_link_quote is not None
            else None
        )
        # S1: Ignore any verification_status submitted by the builder; server computes it later.
        valid_entries.append(
            (
                new_event_id,
                ev,
                actor,
                action,
                mask_sensitive_text(raw_summary),
                mask_sensitive_text(quote)[: settings.quote_max_chars],
                resolved_target_id,
                masked_link_quote,
                target_link_status,
            )
        )

    if rejected_items:
        res = db.execute(
            update(ExtractionWindow)
            .where(
                ExtractionWindow.project_id == project_id,
                ExtractionWindow.id == win_row.id,
                ExtractionWindow.status == "ISSUED",
                ExtractionWindow.attempts < settings.builder_window_max_attempts,
            )
            .values(
                attempts=ExtractionWindow.attempts + 1,
                rejected_count=ExtractionWindow.rejected_count + len(rejected_items),
                status=case(
                    (
                        ExtractionWindow.attempts + 1 >= settings.builder_window_max_attempts,
                        "EXHAUSTED",
                    ),
                    else_="ISSUED",
                ),
            )
        )
        if res.rowcount != 1:
            db.rollback()
            db.refresh(win_row)
            if win_row.status in {"SUBMITTED", "SUBMITTED_EMPTY"}:
                return _handle_completed_window_resubmit(
                    db, settings, project_id=project_id, win_row=win_row, events=events
                )
            return {
                "error": "MAX_WINDOW_ATTEMPTS_EXCEEDED",
                "message": (
                    f"창별 최대 제출 시도 수({settings.builder_window_max_attempts}회)를 "
                    "초과했습니다."
                ),
            }
        db.commit()
        db.refresh(win_row)
        if win_row.status == "EXHAUSTED":
            WINDOW_DELIVERY.forget(win_row.id)
        return cap_tool_response(
            {
                "project_id": project_id,
                "window_id": win_row.id,
                "status": win_row.status,
                "attempts": win_row.attempts,
                "max_attempts": settings.builder_window_max_attempts,
                "accepted_count": 0,
                "rejected_count": len(rejected_items),
                "rejected_items": rejected_items,
                "accepted_event_ids": [],
                "retryable": win_row.status == "ISSUED",
            },
            max_chars=settings.mcp_max_response_chars,
        )

    new_status = "SUBMITTED" if valid_entries else "SUBMITTED_EMPTY"
    now = datetime.now(UTC)
    res = db.execute(
        update(ExtractionWindow)
        .where(
            ExtractionWindow.project_id == project_id,
            ExtractionWindow.id == win_row.id,
            ExtractionWindow.status == "ISSUED",
            ExtractionWindow.attempts < settings.builder_window_max_attempts,
        )
        .values(
            status=new_status,
            attempts=ExtractionWindow.attempts + 1,
            submitted_at=now,
            submission_fingerprint=_submission_fingerprint(events),
        )
    )
    if res.rowcount != 1:
        db.rollback()
        db.refresh(win_row)
        if win_row.status in {"SUBMITTED", "SUBMITTED_EMPTY"}:
            return _handle_completed_window_resubmit(
                db, settings, project_id=project_id, win_row=win_row, events=events
            )
        return {
            "error": "MAX_WINDOW_ATTEMPTS_EXCEEDED",
            "message": (
                f"창별 최대 제출 시도 수({settings.builder_window_max_attempts}회)를 초과했습니다."
            ),
        }

    db.refresh(win_row)
    accepted_ids: list[str] = []
    for (
        event_id,
        ev,
        actor,
        action,
        masked_summary,
        masked_quote,
        resolved_target_id,
        masked_link_quote,
        target_link_status,
    ) in valid_entries:
        db.add(
            DevelopmentEvent(
                id=event_id,
                project_id=project_id,
                actor=actor,
                action=action,
                summary=masked_summary,
                source_origin="builder_agent",
                window_id=win_row.id,
                quote_text=masked_quote,
                attempt_count=win_row.attempts,
                target_decision_event_id=resolved_target_id,
                batch_index=len(accepted_ids),
                target_link_quote=masked_link_quote,
                target_link_status=target_link_status,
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

    db.commit()
    WINDOW_DELIVERY.forget(win_row.id)
    return cap_tool_response(
        {
            "project_id": project_id,
            "window_id": win_row.id,
            "status": win_row.status,
            "attempts": win_row.attempts,
            "max_attempts": settings.builder_window_max_attempts,
            "accepted_count": len(accepted_ids),
            "rejected_count": 0,
            "rejected_items": [],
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
    # PR1 (1.3): Finalize repo attachment and baseline_commit BEFORE checking reuse or
    # creating the AgentRun snapshot; never commit inside the helper mid-finalize.
    repo_root, allowed_scope = resolve_crosscheck_repo_context(db, settings, proj, commit=False)
    repo_link_status = resolve_private_repo_link_status(db, proj, repo_root=repo_root)
    current_snapshot = _build_finalize_snapshot(
        submitted_windows=list(submitted_windows),
        empty_submitted_windows=list(empty_submitted_windows),
        repo_ready=repo_root is not None,
        baseline_commit=proj.baseline_commit,
        allowed_scope=allowed_scope,
        goal=clean_goal,
        commit_range=settings.crosscheck_commit_range,
    )

    new_submitted = [w for w in submitted_windows if _pending(w)]
    new_empty = [w for w in empty_submitted_windows if _pending(w)]
    if not new_submitted and not new_empty:
        if previous_run is not None and _snapshot_matches(previous_run, current_snapshot):
            return _reused_finalize_response(
                db,
                settings,
                project_id=project_id,
                run=previous_run,
                baseline_commit=proj.baseline_commit,
                repo_link_status=repo_link_status,
                repo_ready=repo_root is not None,
            )
    if previous_run is not None and (
        not (new_submitted or new_empty)
        or not _snapshot_matches(previous_run, current_snapshot, compare_windows=False)
    ):
        # Context changes affect earlier windows even when new windows are also present.
        _replace_unreviewed_summary_claims(db, project_id=project_id)
        new_submitted, new_empty = list(submitted_windows), list(empty_submitted_windows)
    elif previous_run is None:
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

    # TC-26 run-unit rule: the event count is scoped to the windows processed by this run.
    builder_events = db.scalars(
        select(DevelopmentEvent).where(
            DevelopmentEvent.project_id == project_id,
            DevelopmentEvent.window_id.in_(submitted_win_ids),
        )
    ).all()
    claim_id = uuid.uuid4().hex[:16]
    db.add(
        Claim(
            id=claim_id,
            project_id=project_id,
            statement=clean_goal,
            verification_status="UNDETERMINED",
            uncertainty_reason=SUMMARY_UNCERTAINTY_REASON,
            created_run_id=run_id,
            claim_kind="summary",
        )
    )
    # Claims query the decision links written above with session autoflush disabled.
    db.flush()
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
    crosscheck_status, crosscheck_notice = _git_crosscheck_fields(
        repo_ready=repo_root is not None, repo_link_status=repo_link_status
    )
    run_row = db.get(AgentRun, run_id)
    if run_row is not None:
        run_row.counters = {
            **(run_row.counters or {}),
            "empty_submitted_messages": len(set(empty_ev_ids)),
            "event_count": len(builder_events),
            "decision_count": len(decision_ids),
            "decision_claim_count": len(decision_claim_ids),
            "repo_link_status": repo_link_status,
            "snapshot": current_snapshot,
        }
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
    db.commit()

    return cap_tool_response(
        {
            "accepted": True,
            "reused": False,
            "job_id": job_id,
            "mode": "finalize_builder_extraction",
            "project_id": project_id,
            "run_id": run_id,
            "baseline_commit": proj.baseline_commit,
            "repo_link_status": repo_link_status,
            "git_crosscheck_status": crosscheck_status,
            **({"git_crosscheck_notice": crosscheck_notice} if crosscheck_notice else {}),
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
            "verification_status": "UNDETERMINED",
            "uncertainty_reason": SUMMARY_UNCERTAINTY_REASON,
        },
        max_chars=settings.mcp_max_response_chars,
    )
