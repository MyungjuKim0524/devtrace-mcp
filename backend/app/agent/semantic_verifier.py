"""Semantic verification and decision linking (T01-14, EVIDENCE_POLICY §검증 절차)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.agent.event_extractor import ExtractedEvent

VerificationStatus = Literal[
    "DIRECT_OBSERVED",
    "CORROBORATED",
    "INFERRED",
    "USER_STATEMENT",
    "UNDETERMINED",
]


class SemanticVerificationOutput(BaseModel):
    verification_status: VerificationStatus
    uncertainty_reason: str | None = None
    linked_previous_decision_id: str | None = None
    policy_notes: list[str] = Field(default_factory=list)


def verify_claim_semantics(
    *,
    events: list[ExtractedEvent],
    has_code_or_test_evidence: bool,
    has_conflict: bool = False,
    previous_decision_id: str | None = None,
) -> SemanticVerificationOutput:
    """Apply EVIDENCE_POLICY regression rules (approval != design, unverified AI done, reversal)."""
    if has_conflict or not events:
        return SemanticVerificationOutput(
            verification_status="UNDETERMINED",
            uncertainty_reason="근거가 누락되었거나 문서·구현 간 충돌이 있습니다.",
        )

    actions = {ev.action for ev in events}
    notes: list[str] = []

    if actions == {"APPROVE"}:
        notes.append("단순 승인(APPROVE)은 설계 기여 또는 아이디어 최초 제안으로 해석하지 않음.")
        return SemanticVerificationOutput(
            verification_status="DIRECT_OBSERVED",
            policy_notes=notes,
        )

    if "REVISE" in actions and previous_decision_id:
        notes.append(f"이전 결정({previous_decision_id})의 번복/수정으로 연결됨.")

    # AI claimed completion or proposal without actual code/test evidence -> UNDETERMINED
    if not has_code_or_test_evidence and ("IMPLEMENT" in actions or "VERIFY" in actions):
        return SemanticVerificationOutput(
            verification_status="UNDETERMINED",
            uncertainty_reason="구현 또는 검증 주장에 대한 실제 코드·테스트 근거가 없습니다.",
            linked_previous_decision_id=previous_decision_id if "REVISE" in actions else None,
            policy_notes=notes,
        )

    if has_code_or_test_evidence and len({ev.evidence_locators[0] for ev in events}) >= 2:
        return SemanticVerificationOutput(
            verification_status="CORROBORATED",
            linked_previous_decision_id=previous_decision_id if "REVISE" in actions else None,
            policy_notes=notes,
        )

    return SemanticVerificationOutput(
        verification_status="DIRECT_OBSERVED" if has_code_or_test_evidence else "INFERRED",
        uncertainty_reason=None if has_code_or_test_evidence else "대화 근거만 존재(구현 미교차).",
        linked_previous_decision_id=previous_decision_id if "REVISE" in actions else None,
        policy_notes=notes,
    )
