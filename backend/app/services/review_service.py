"""Human Review submission and safe run resume service (T01-18)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agent.harness import BudgetTracker, ExecutionBudget, RunState, transition_state
from app.db.models import Claim, DevelopmentEvent, Review
from app.security.masking import mask_sensitive_text


class ReviewResumeError(ValueError):
    """Raised when review submission or resume violates project/commit/budget checks."""


class ReviewResumeResult(BaseModel):
    review_id: str
    run_state: RunState
    termination_reason: str | None = None


def create_review_record(
    session: Session,
    *,
    project_id: str,
    target_kind: Literal["claim", "event"],
    target_id: str,
    action: Literal["confirm", "defer"],
    user_statement: str,
    max_statement_chars: int = 1000,
    max_reviews_per_project: int = 200,
    commit: bool = True,
) -> Review:
    """Validate target ownership/limits and persist a USER_STATEMENT Review row."""
    if target_kind not in {"claim", "event"}:
        raise ReviewResumeError("지원하지 않는 리뷰 대상 유형입니다.")
    if action not in {"confirm", "defer"}:
        raise ReviewResumeError("지원하지 않는 리뷰 동작입니다.")

    cleaned = mask_sensitive_text((user_statement or "").strip())
    if not cleaned:
        raise ReviewResumeError("사용자 진술(user_statement)은 비어 있을 수 없습니다.")
    if len(cleaned) > max_statement_chars:
        raise ReviewResumeError(
            f"사용자 진술은 최대 {max_statement_chars}자까지 입력할 수 있습니다."
        )

    existing_count = (
        session.scalar(
            select(func.count()).select_from(Review).where(Review.project_id == project_id)
        )
        or 0
    )
    if existing_count >= max_reviews_per_project:
        raise ReviewResumeError(
            f"프로젝트당 최대 리뷰 수({max_reviews_per_project}건)를 초과했습니다."
        )

    if target_kind == "claim":
        target = session.scalar(
            select(Claim.id).where(Claim.project_id == project_id, Claim.id == target_id)
        )
    else:
        target = session.scalar(
            select(DevelopmentEvent.id).where(
                DevelopmentEvent.project_id == project_id,
                DevelopmentEvent.id == target_id,
            )
        )
    if target is None:
        raise ReviewResumeError("해당 프로젝트에서 리뷰 대상을 찾을 수 없습니다.")

    review = Review(
        project_id=project_id,
        claim_id=target_id if target_kind == "claim" else None,
        event_id=target_id if target_kind == "event" else None,
        review_status="confirmed" if action == "confirm" else "deferred",
        user_statement=cleaned,
    )
    session.add(review)
    if commit:
        session.commit()
    else:
        session.flush()
    return review


def submit_review_and_resume(
    session: Session,
    *,
    project_id: str,
    run_project_id: str,
    run_baseline_commit: str,
    expected_baseline_commit: str,
    current_state: RunState,
    budget: ExecutionBudget,
    iterations_used: int,
    tool_calls_used: int,
    target_kind: Literal["claim", "event"],
    target_id: str,
    action: Literal["confirm", "defer"],
    user_statement: str,
    max_statement_chars: int = 1000,
    max_reviews_per_project: int = 200,
) -> ReviewResumeResult:
    """Save USER_STATEMENT separately from original evidence and re-validate before resuming."""
    if current_state != "awaiting_review":
        raise ReviewResumeError("Run must be in awaiting_review state.")
    if project_id != run_project_id:
        raise ReviewResumeError("Cross-project review resume blocked.")
    if run_baseline_commit != expected_baseline_commit:
        raise ReviewResumeError("Baseline commit mismatch on resume.")

    review = create_review_record(
        session,
        project_id=project_id,
        target_kind=target_kind,
        target_id=target_id,
        action=action,
        user_statement=user_statement,
        max_statement_chars=max_statement_chars,
        max_reviews_per_project=max_reviews_per_project,
        commit=True,
    )

    if action == "defer":
        next_state = transition_state(current_state, "partial")
        return ReviewResumeResult(
            review_id=review.id,
            run_state=next_state,
            termination_reason="review_deferred",
        )

    tracker = BudgetTracker(budget)
    tracker.iterations = iterations_used
    tracker.tool_calls = tool_calls_used
    if reason := tracker.check_can_continue():
        next_state = transition_state(current_state, "partial")
        return ReviewResumeResult(
            review_id=review.id,
            run_state=next_state,
            termination_reason=reason,
        )

    resumed = transition_state(current_state, "running")
    completed = transition_state(resumed, "completed")
    return ReviewResumeResult(
        review_id=review.id,
        run_state=completed,
        termination_reason="completed",
    )
