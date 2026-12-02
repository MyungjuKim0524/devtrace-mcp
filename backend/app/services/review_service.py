"""Human Review submission and safe run resume service (T01-18)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.agent.harness import BudgetTracker, ExecutionBudget, RunState, transition_state
from app.db.models import Review


class ReviewResumeError(ValueError):
    """Raised when review submission or resume violates project/commit/budget checks."""


class ReviewResumeResult(BaseModel):
    review_id: str
    run_state: RunState
    termination_reason: str | None = None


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
) -> ReviewResumeResult:
    """Save USER_STATEMENT separately from original evidence and re-validate before resuming."""
    if current_state != "awaiting_review":
        raise ReviewResumeError("Run must be in awaiting_review state.")
    if project_id != run_project_id:
        raise ReviewResumeError("Cross-project review resume blocked.")
    if run_baseline_commit != expected_baseline_commit:
        raise ReviewResumeError("Baseline commit mismatch on resume.")

    review = Review(
        project_id=project_id,
        claim_id=target_id if target_kind == "claim" else None,
        event_id=target_id if target_kind == "event" else None,
        review_status="confirmed" if action == "confirm" else "deferred",
        user_statement=user_statement,
    )
    session.add(review)
    session.commit()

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
