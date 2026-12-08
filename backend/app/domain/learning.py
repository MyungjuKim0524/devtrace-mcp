"""Socratic learning state machine, bounded evaluation contracts, and grounding filters (P3)."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class LearningState(StrEnum):
    """Supported Socratic understanding states (no numeric score or %)."""

    UNASSESSED = "UNASSESSED"
    NEEDS_LEARNING = "NEEDS_LEARNING"
    PARTIAL_UNDERSTANDING = "PARTIAL_UNDERSTANDING"
    EXPLAINABLE = "EXPLAINABLE"


class LearningAction(StrEnum):
    """Supported user actions on a learning question."""

    ANSWER = "answer"
    HINT = "hint"
    EXPLAIN = "explain"
    SKIP = "skip"
    # TC-68 (owner approval): answer a finished question again; progress is not changed.
    REVIEW = "review"


class NextAction(StrEnum):
    """Server-owned state machine transitions."""

    CONCEPT_HINT = "CONCEPT_HINT"
    EVIDENCE_HINT = "EVIDENCE_HINT"
    EXPLAIN_AND_REVERIFY = "EXPLAIN_AND_REVERIFY"
    NEXT_QUESTION = "NEXT_QUESTION"
    COUNTERFACTUAL = "COUNTERFACTUAL"
    BUDGET_STOP = "BUDGET_STOP"
    SESSION_COMPLETE = "SESSION_COMPLETE"
    REVIEW_DONE = "REVIEW_DONE"  # a review answer was graded; the current question is unchanged


class SessionStatus(StrEnum):
    """Learning session lifecycle status."""

    ACTIVE = "ACTIVE"
    COMPLETED = "COMPLETED"
    BUDGET_STOP = "BUDGET_STOP"


class LLMSocraticEvalCandidate(BaseModel):
    """Structured LLM evaluation candidate (never commits directly without server grounding)."""

    confirmed_points: list[str] = Field(default_factory=list, max_length=10)
    missing_points: list[str] = Field(default_factory=list, max_length=10)
    contradiction_detected: bool = False
    proposed_assessment: Literal[
        "NEEDS_LEARNING",
        "PARTIAL_UNDERSTANDING",
        "EXPLAINABLE",
    ]
    grounded_evidence_ids: list[str] = Field(default_factory=list, max_length=5)
    hint_or_feedback: str = Field(default="", max_length=600)


def filter_llm_candidate_by_grounding(
    candidate: LLMSocraticEvalCandidate,
    *,
    fetched_evidence_ids: set[str],
    scope: str,
) -> tuple[LearningState, list[str], list[str], list[str], bool]:
    """Strip ungrounded confirmed points and enforce what_if / contradiction invariants.

    Returns (assessment, confirmed_points, missing_points, valid_evidence_ids, contradiction).
    """
    valid_eids = [eid for eid in candidate.grounded_evidence_ids if eid in fetched_evidence_ids]
    confirmed = list(candidate.confirmed_points)
    missing = list(candidate.missing_points)
    contradiction = bool(candidate.contradiction_detected)

    if scope == "what_if":
        # what_if evaluates reasoning only; never grants EXPLAINABLE alone.
        if contradiction or candidate.proposed_assessment == LearningState.NEEDS_LEARNING.value:
            return LearningState.NEEDS_LEARNING, [], missing, valid_eids, contradiction
        return (
            LearningState.PARTIAL_UNDERSTANDING,
            confirmed,
            missing,
            valid_eids,
            False,
        )

    if not valid_eids:
        # Remove ungrounded confirmed points when no fetched evidence supports them.
        confirmed = []
        return LearningState.NEEDS_LEARNING, confirmed, missing, [], contradiction

    if contradiction:
        return LearningState.NEEDS_LEARNING, confirmed, missing, valid_eids, True

    assessment = LearningState(candidate.proposed_assessment)
    if assessment == LearningState.EXPLAINABLE and missing:
        assessment = LearningState.PARTIAL_UNDERSTANDING
    return assessment, confirmed, missing, valid_eids, False


def compute_next_action_and_state(
    *,
    scope: str,
    action: LearningAction,
    evaluated_state: LearningState,
    attempt_no: int,
    max_attempts_per_question: int,
    prev_next_action: str | None,
    has_next_question: bool,
    next_question_scope: str | None,
    session_budget_exhausted: bool,
    missing_points: list[str],
    contradiction_detected: bool,
) -> tuple[LearningState, NextAction, SessionStatus]:
    """Deterministic server-side Socratic transition (no monotonic promotion).

    Ladder on non-EXPLAINABLE answers:
    1st attempt -> CONCEPT_HINT
    2nd attempt (when < max_attempts) -> EVIDENCE_HINT
    3rd / max_attempts (or explicit explain) -> EXPLAIN_AND_REVERIFY (allows 1 re-verify)
    After EXPLAIN_AND_REVERIFY (or > max_attempts) failure -> next question (TC-68), or
    BUDGET_STOP when it was the last question
    """
    if action == LearningAction.SKIP:
        if session_budget_exhausted:
            return LearningState.UNASSESSED, NextAction.BUDGET_STOP, SessionStatus.BUDGET_STOP
        if has_next_question:
            nxt = (
                NextAction.COUNTERFACTUAL
                if next_question_scope == "what_if"
                else NextAction.NEXT_QUESTION
            )
            return LearningState.UNASSESSED, nxt, SessionStatus.ACTIVE
        return LearningState.UNASSESSED, NextAction.SESSION_COMPLETE, SessionStatus.COMPLETED

    # Enforce what_if cap: never EXPLAINABLE
    effective_state = evaluated_state
    if scope == "what_if" and effective_state == LearningState.EXPLAINABLE:
        effective_state = LearningState.PARTIAL_UNDERSTANDING

    # Success path for normal questions
    if scope != "what_if" and effective_state == LearningState.EXPLAINABLE:
        if has_next_question:
            nxt = (
                NextAction.COUNTERFACTUAL
                if next_question_scope == "what_if"
                else NextAction.NEXT_QUESTION
            )
            return effective_state, nxt, SessionStatus.ACTIVE
        return effective_state, NextAction.SESSION_COMPLETE, SessionStatus.COMPLETED

    # Covered path: every key point mentioned without contradiction (what_if reasoning, or a
    # rule-only answer that may not claim EXPLAINABLE — TC-68 P2). Move on; label stays PARTIAL.
    if (
        effective_state == LearningState.PARTIAL_UNDERSTANDING
        and not missing_points
        and not contradiction_detected
        and action == LearningAction.ANSWER
    ):
        if has_next_question:
            nxt = (
                NextAction.COUNTERFACTUAL
                if next_question_scope == "what_if"
                else NextAction.NEXT_QUESTION
            )
            return effective_state, nxt, SessionStatus.ACTIVE
        return effective_state, NextAction.SESSION_COMPLETE, SessionStatus.COMPLETED

    # Re-verification failure or budget exhaustion -> BUDGET_STOP
    if session_budget_exhausted:
        return effective_state, NextAction.BUDGET_STOP, SessionStatus.BUDGET_STOP

    # The question's ladder is used up (explanation + one re-verify, or over the attempt cap).
    # TC-68 (owner approval): leave this question as is and move to the next one; only the
    # last question ends the session, so one hard question no longer blocks the others.
    if (
        prev_next_action == NextAction.EXPLAIN_AND_REVERIFY.value
        or attempt_no > max_attempts_per_question
    ):
        if has_next_question:
            nxt = (
                NextAction.COUNTERFACTUAL
                if next_question_scope == "what_if"
                else NextAction.NEXT_QUESTION
            )
            return effective_state, nxt, SessionStatus.ACTIVE
        return effective_state, NextAction.BUDGET_STOP, SessionStatus.BUDGET_STOP

    if action == LearningAction.EXPLAIN or attempt_no >= max_attempts_per_question:
        return effective_state, NextAction.EXPLAIN_AND_REVERIFY, SessionStatus.ACTIVE

    if attempt_no == 1:
        return effective_state, NextAction.CONCEPT_HINT, SessionStatus.ACTIVE

    return effective_state, NextAction.EVIDENCE_HINT, SessionStatus.ACTIVE


def compute_overall_session_state(question_items: list[tuple[str, str]]) -> str:
    """Compute overall session state from (scope, status) pairs.

    what_if-only progress cannot make the overall session EXPLAINABLE.
    """
    if not question_items:
        return LearningState.UNASSESSED.value

    non_what_if = [st for sc, st in question_items if sc != "what_if"]
    all_statuses = [st for _, st in question_items]

    if all(st == LearningState.UNASSESSED.value for st in all_statuses):
        return LearningState.UNASSESSED.value

    if non_what_if and all(st == LearningState.EXPLAINABLE.value for st in non_what_if):
        return LearningState.EXPLAINABLE.value

    if any(
        st in (LearningState.PARTIAL_UNDERSTANDING.value, LearningState.EXPLAINABLE.value)
        for st in all_statuses
    ):
        return LearningState.PARTIAL_UNDERSTANDING.value

    return LearningState.NEEDS_LEARNING.value
