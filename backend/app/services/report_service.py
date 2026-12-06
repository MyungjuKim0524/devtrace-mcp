"""Report aggregation service (T01-19): events, decisions, claims, unknowns, and refs."""

from __future__ import annotations

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import (
    Claim,
    ClaimEvidence,
    DecisionRecord,
    DevelopmentEvent,
    Evidence,
    Project,
    Review,
    Source,
)
from app.services.event_ordering import order_events_by_log_seq


class ReportClaimItem(BaseModel):
    claim_id: str
    claim_kind: str = "summary"
    decision_id: str | None = None
    statement: str
    actor: str = "UNKNOWN"
    verification_status: str
    uncertainty_reason: str | None = None
    created_run_id: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class ReportEvidenceRef(BaseModel):
    evidence_id: str
    source_type: str
    locator: str
    version: str


class ProjectReport(BaseModel):
    project_id: str
    baseline_commit: str
    events: list[dict[str, object]] = Field(default_factory=list)
    decisions: list[dict[str, object]] = Field(default_factory=list)
    claims: list[ReportClaimItem] = Field(default_factory=list)
    unknowns: list[ReportClaimItem] = Field(default_factory=list)
    reviews: list[dict[str, object]] = Field(default_factory=list)
    evidence_refs: list[ReportEvidenceRef] = Field(default_factory=list)


def build_project_report(session: Session, project_id: str) -> ProjectReport | None:
    """Aggregate project-scoped observed events, decisions, claims, unknowns, and reviews."""
    project = session.get(Project, project_id)
    if project is None:
        return None

    ev_rows = order_events_by_log_seq(
        session,
        project_id=project_id,
        events=session.scalars(
            select(DevelopmentEvent).where(DevelopmentEvent.project_id == project_id)
        ).all(),
    )
    dec_rows = session.scalars(
        select(DecisionRecord).where(DecisionRecord.project_id == project_id)
    ).all()
    claim_rows = session.scalars(select(Claim).where(Claim.project_id == project_id)).all()
    ce_rows = session.scalars(
        select(ClaimEvidence).where(ClaimEvidence.project_id == project_id)
    ).all()
    rev_rows = session.scalars(select(Review).where(Review.project_id == project_id)).all()
    ev_src_rows = session.execute(
        select(Evidence, Source)
        .join(Source, Evidence.source_id == Source.id)
        .where(Evidence.project_id == project_id)
    ).all()

    ev_ids_by_claim: dict[str, list[str]] = {}
    for ce in ce_rows:
        ev_ids_by_claim.setdefault(ce.claim_id, []).append(ce.evidence_id)

    claims: list[ReportClaimItem] = []
    unknowns: list[ReportClaimItem] = []
    for clm in claim_rows:
        item = ReportClaimItem(
            claim_id=clm.id,
            claim_kind=clm.claim_kind or "summary",
            decision_id=clm.decision_id,
            statement=clm.statement,
            verification_status=clm.verification_status,
            uncertainty_reason=clm.uncertainty_reason,
            created_run_id=clm.created_run_id,
            evidence_ids=ev_ids_by_claim.get(clm.id, []),
        )
        claims.append(item)
        if clm.verification_status in {"UNDETERMINED", "INFERRED"}:
            unknowns.append(item)

    evidence_refs = [
        ReportEvidenceRef(
            evidence_id=ev.id,
            source_type=src.kind,
            locator=ev.locator,
            version=src.version,
        )
        for ev, src in ev_src_rows
    ]

    return ProjectReport(
        project_id=project.id,
        baseline_commit=project.baseline_commit,
        events=[
            {
                "event_id": e.id,
                "actor": e.actor,
                "action": e.action,
                "summary": e.summary,
                "source_origin": e.source_origin,
                "window_id": e.window_id,
                "attempt_count": e.attempt_count,
            }
            for e in ev_rows
        ],
        decisions=[
            {
                "decision_id": d.id,
                "problem": d.problem,
                "decision": d.decision,
                "state": d.state,
                "previous_id": d.previous_id,
            }
            for d in dec_rows
        ],
        claims=claims,
        unknowns=unknowns,
        reviews=[
            {
                "review_id": r.id,
                "claim_id": r.claim_id,
                "event_id": r.event_id,
                "review_status": r.review_status,
                "user_statement": r.user_statement,
            }
            for r in rev_rows
        ],
        evidence_refs=evidence_refs,
    )
