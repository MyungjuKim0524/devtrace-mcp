"""Deterministic reference verification against DB Evidence (T01-13)."""

from __future__ import annotations

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Evidence, Source
from app.domain.source_kinds import VERSIONED_REPO_KINDS


class ReferenceVerificationResult(BaseModel):
    valid: bool
    verified_evidence_ids: list[str]
    rejected_refs: list[str]
    reason: str | None = None


def verify_evidence_references(
    session: Session,
    *,
    project_id: str,
    baseline_commit: str,
    evidence_ids: list[str],
) -> ReferenceVerificationResult:
    """Verify every evidence_id exists in the same project_id and matches baseline_commit."""
    if not evidence_ids:
        return ReferenceVerificationResult(
            valid=False,
            verified_evidence_ids=[],
            rejected_refs=[],
            reason="No evidence references provided.",
        )

    stmt = (
        select(Evidence, Source)
        .join(Source, Evidence.source_id == Source.id)
        .where(
            Evidence.project_id == project_id,
            Evidence.id.in_(evidence_ids),
        )
    )
    rows = session.execute(stmt).all()
    found_by_id: dict[str, tuple[Evidence, Source]] = {ev.id: (ev, src) for ev, src in rows}

    verified: list[str] = []
    rejected: list[str] = []
    for eid in evidence_ids:
        pair = found_by_id.get(eid)
        if pair is None:
            rejected.append(eid)
            continue
        ev, src = pair
        # For commit/code/repo-doc sources, version must match baseline_commit
        if (
            src.kind in VERSIONED_REPO_KINDS
            and src.version != baseline_commit
        ):
            rejected.append(eid)
            continue
        verified.append(ev.id)

    if rejected:
        return ReferenceVerificationResult(
            valid=False,
            verified_evidence_ids=verified,
            rejected_refs=rejected,
            reason="Invalid, cross-project, or mismatched-version evidence references.",
        )
    return ReferenceVerificationResult(
        valid=True,
        verified_evidence_ids=verified,
        rejected_refs=[],
    )


def resolve_verified_claim_evidence(
    session: Session,
    *,
    project_id: str,
    baseline_commit: str,
    verification_status: str,
    evidence_locators: list[str],
) -> list[str]:
    """Return evidence ids that may be linked to a claim (ADR-017, EVIDENCE_POLICY).

    Only evidence actually cited by extracted events (by locator) AND passing reference
    verification is linked. UNDETERMINED claims get no links: their uncertainty reason is
    shown instead. Never fall back to positional/arbitrary evidence.
    """
    if verification_status == "UNDETERMINED":
        return []
    locators = list(dict.fromkeys(loc for loc in evidence_locators if loc))
    if not locators:
        return []
    candidate_ids = list(
        dict.fromkeys(
            session.scalars(
                select(Evidence.id).where(
                    Evidence.project_id == project_id,
                    Evidence.locator.in_(locators),
                )
            ).all()
        )
    )
    if not candidate_ids:
        return []
    result = verify_evidence_references(
        session,
        project_id=project_id,
        baseline_commit=baseline_commit,
        evidence_ids=candidate_ids,
    )
    return result.verified_evidence_ids
