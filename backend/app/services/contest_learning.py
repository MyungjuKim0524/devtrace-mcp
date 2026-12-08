"""Contest MCP adapters for P3 Socratic learning sessions (ADR-030).

The state machine, grading, and storage live in ``learning_service`` (shared with the local
REST API). This module only adds the contest boundary rules:

- project access through ``resolve_accessible_project`` (public demo / Path B projects, or a
  private project with its project_token), and a private project past its retention window
  is treated as missing even before the cleanup sweep removes it;
- session retention capped at the private-project retention (default 72h);
- every server LLM call reserves one unit of the shared contest daily quota first, and an
  exhausted quota falls back to rule-only grading;
- compact responses capped to the builder tool-result limit;
- service exceptions mapped to ``{"error", "message"}`` envelopes (no internals).

A learning session id is a random UUID returned only to its creator; it is the capability
for reading or answering that session (no listing tool exists).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.db.models import Project
from app.interfaces.llm import LLMClient
from app.services.contest_investigation import consume_llm_daily_quota
from app.services.contest_mcp_tools import resolve_accessible_project
from app.services.contest_private_logs import is_private_project_expired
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
    submit_learning_answer_service,
)
from app.tools.contest_mcp_common import cap_tool_response

_PROJECT_NOT_FOUND = {"error": "PROJECT_NOT_FOUND", "message": "해당 프로젝트를 찾을 수 없습니다."}
_DEFAULT_MCP_HISTORY = 5


def _resolve_project(
    db: Session, settings: Settings, project_id: str, project_token: str | None
) -> Project | None:
    proj = resolve_accessible_project(db, project_id, project_token)
    if proj is None:
        return None
    if proj.visibility == "private" and is_private_project_expired(
        proj, settings, datetime.now(UTC)
    ):
        return None
    return proj


def _error(code: str, message: str) -> dict[str, Any]:
    return {"error": code, "message": message}


def _compact_question(q: dict[str, Any]) -> dict[str, Any]:
    return {
        "question_id": q["question_id"],
        "level": q["level"],
        "scope": q["scope"],
        "status": q["status"],
        "attempt_count": q["attempt_count"],
    }


def start_learning_session_contest(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    project_token: str | None = None,
    mode: str = "learning",
    goal: str = "",
    level: str | None = None,
) -> dict[str, Any]:
    if _resolve_project(db, settings, project_id, project_token) is None:
        return dict(_PROJECT_NOT_FOUND)
    try:
        created = create_learning_session_service(
            db,
            settings,
            project_id=project_id,
            mode=mode,
            goal=goal,
            level=level,
            retention_hours=settings.private_project_retention_hours,
        )
    except LearningNotFoundError as exc:
        return _error(exc.code, exc.message)
    except InsufficientGroundingError as exc:
        return _error("INSUFFICIENT_GROUNDING", str(exc))
    except LearningValidationError as exc:
        return _error("INVALID_REQUEST", str(exc))
    payload = {
        "session_id": created["session_id"],
        "project_id": created["project_id"],
        "baseline_commit": created["baseline_commit"],
        "mode": created["mode"],
        "status": created["status"],
        "current_level": created["current_level"],
        "termination_reason": created.get("termination_reason"),
        "allowed_next_tools": created.get("allowed_next_tools", []),
        "question": created["question"],
        "questions": [_compact_question(q) for q in created["questions"]],
        "budgets": created["budgets"],
        "notice": (
            "session_id는 이 학습 세션에 접근하는 열쇠입니다. 사용자 답변은 마스킹 발췌만 "
            "저장되고 보관 기간이 지나면 자동 삭제됩니다. 점수·%는 산출하지 않습니다."
        ),
    }
    return cap_tool_response(payload, max_chars=settings.mcp_max_response_chars)


def answer_learning_question_contest(
    db: Session,
    session_factory: sessionmaker[Session],
    settings: Settings,
    *,
    project_id: str,
    session_id: str,
    question_id: str,
    answer: str = "",
    action: str = "answer",
    idempotency_key: str | None = None,
    expected_attempt_version: int | None = None,
    project_token: str | None = None,
    reserve_llm_call: Callable[[], bool] | None = None,
    llm_client_override: LLMClient | None = None,
) -> dict[str, Any]:
    if _resolve_project(db, settings, project_id, project_token) is None:
        return dict(_PROJECT_NOT_FOUND)

    def _reserve_shared_quota() -> bool:
        return consume_llm_daily_quota(session_factory, settings, project_id=project_id) is None

    try:
        result = submit_learning_answer_service(
            db,
            settings,
            project_id=project_id,
            session_id=session_id,
            question_id=question_id,
            answer=answer,
            action=action,
            idempotency_key=idempotency_key,
            expected_attempt_version=expected_attempt_version,
            reserve_llm_call=reserve_llm_call or _reserve_shared_quota,
            llm_client_override=llm_client_override,
        )
    except LearningNotFoundError as exc:
        return _error(exc.code, exc.message)
    except AnswerTooLargeError as exc:
        return _error("ANSWER_TOO_LARGE", str(exc))
    except LearningValidationError as exc:
        return _error("INVALID_REQUEST", str(exc))
    except BaselineMismatchError as exc:
        return _error("BASELINE_MISMATCH", str(exc))
    except IdempotencyConflictError as exc:
        return _error("IDEMPOTENCY_CONFLICT", str(exc))
    except SessionClosedError as exc:
        return _error("SESSION_CLOSED", str(exc))
    except QuestionNotCurrentError as exc:
        return _error("QUESTION_NOT_CURRENT", str(exc))
    except QuestionNotClosedError as exc:
        return _error("QUESTION_NOT_CLOSED", str(exc))
    except LearningLLMFailureError as exc:
        return _error(exc.code, exc.message)
    return cap_tool_response(result, max_chars=settings.mcp_max_response_chars)


def get_learning_session_contest(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    session_id: str,
    history_limit: int = _DEFAULT_MCP_HISTORY,
    project_token: str | None = None,
) -> dict[str, Any]:
    if _resolve_project(db, settings, project_id, project_token) is None:
        return dict(_PROJECT_NOT_FOUND)
    try:
        view = get_learning_session_service(
            db,
            project_id=project_id,
            session_id=session_id,
            history_limit=max(1, min(int(history_limit), 20)),
        )
    except LearningNotFoundError as exc:
        return _error(exc.code, exc.message)
    expires = view.get("retention_expires_at")
    view["retention_expires_at"] = expires.isoformat() if isinstance(expires, datetime) else None
    # Single-turn builder runs (Playground / marketplace web) do not remember the question that
    # start_learning_session returned, so the current question keeps its text and decision link;
    # the other questions stay compact to fit the response cap.
    current_qid = (view.get("states") or {}).get("current_question_id")
    current = next((q for q in view["questions"] if q["question_id"] == current_qid), None)
    view["current_question"] = (
        {
            **_compact_question(current),
            "question": current["question"],
            "decision_id": (current.get("grounding") or {}).get("decision_id"),
        }
        if current is not None
        else None
    )
    view["questions"] = [_compact_question(q) for q in view["questions"]]
    for att in view["recent_attempts"]:
        created = att.get("created_at")
        att["created_at"] = created.isoformat() if isinstance(created, datetime) else None
    return cap_tool_response(view, max_chars=settings.mcp_max_response_chars)


def delete_learning_session_contest(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    session_id: str,
    project_token: str | None = None,
) -> dict[str, Any]:
    if _resolve_project(db, settings, project_id, project_token) is None:
        return dict(_PROJECT_NOT_FOUND)
    if not delete_learning_session_service(db, project_id=project_id, session_id=session_id):
        return _error("LEARNING_SESSION_NOT_FOUND", "학습 세션을 찾을 수 없습니다.")
    return {"deleted": True, "session_id": session_id}
