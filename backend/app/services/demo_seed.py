"""Demo seed export, Human Review correction, and read-only contest startup loader (TC-05)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import (
    Claim,
    ClaimEvidence,
    DecisionEvent,
    DecisionRecord,
    DevelopmentEvent,
    EventEvidence,
    Evidence,
    Project,
    Review,
    Source,
)
from app.domain.verification_status import normalize_verification_status
from app.security.masking import mask_sensitive_text

SEED_SCHEMA_VERSION = "demo_seed.v1"


def _mask(text: str) -> str:
    return mask_sensitive_text(text)


def _safe_repo_ref(project: Project) -> str:
    if project.source_type == "local_path":
        return f"seed://{project.id}"
    return _mask(project.repository_ref)


def apply_human_review_to_seed(
    db: Session,
    *,
    project_id: str,
    claim_id: str,
    action: Literal["confirm", "defer", "override"],
    user_statement: str,
    new_status: str | None = None,
) -> Review:
    """Record a Human Review correction on a pre-analyzed demo claim before seed export."""
    claim = db.scalar(select(Claim).where(Claim.project_id == project_id, Claim.id == claim_id))
    if claim is None:
        raise ValueError("Target claim not found in project.")

    masked_note = _mask(user_statement)
    review = Review(
        project_id=project_id,
        claim_id=claim_id,
        review_status="confirmed" if action in {"confirm", "override"} else "deferred",
        user_statement=masked_note,
    )
    db.add(review)

    if action == "override" and new_status:
        # TC-52: USER_STATED (legacy alias) is stored as the standard USER_STATEMENT label.
        normalized, _alias = normalize_verification_status(new_status)
        if normalized is None:
            raise ValueError(f"Unsupported verification status: {new_status}")
        new_status = normalized
        claim.verification_status = new_status
        claim.uncertainty_reason = masked_note if new_status == "UNDETERMINED" else None
    elif action == "defer":
        claim.verification_status = "UNDETERMINED"
        claim.uncertainty_reason = masked_note

    db.commit()
    db.refresh(review)
    return review


def export_project_seed(
    db: Session,
    *,
    project_id: str,
    output_path: Path,
) -> dict[str, int]:
    """Export masked, path-safe pre-analyzed project data to a JSON seed file."""
    project = db.get(Project, project_id)
    if project is None:
        raise ValueError("Project not found for seed export.")

    sources = db.scalars(select(Source).where(Source.project_id == project_id)).all()
    evidences = db.scalars(select(Evidence).where(Evidence.project_id == project_id)).all()
    events = db.scalars(
        select(DevelopmentEvent).where(DevelopmentEvent.project_id == project_id)
    ).all()
    ev_links = db.scalars(
        select(EventEvidence).where(EventEvidence.project_id == project_id)
    ).all()
    decisions = db.scalars(
        select(DecisionRecord).where(DecisionRecord.project_id == project_id)
    ).all()
    dec_links = db.scalars(
        select(DecisionEvent).where(DecisionEvent.project_id == project_id)
    ).all()
    claims = db.scalars(select(Claim).where(Claim.project_id == project_id)).all()
    claim_links = db.scalars(
        select(ClaimEvidence).where(ClaimEvidence.project_id == project_id)
    ).all()
    reviews = db.scalars(select(Review).where(Review.project_id == project_id)).all()

    payload: dict[str, Any] = {
        "schema_version": SEED_SCHEMA_VERSION,
        "project": {
            "id": project.id,
            "name": _mask(project.name),
            "source_type": "remote_url"
            if project.source_type == "remote_url"
            else "archive",
            "repository_ref": _safe_repo_ref(project),
            "baseline_commit": project.baseline_commit,
            "allowed_scope": list(project.allowed_scope),
            "consent_scope": project.consent_scope,
        },
        "sources": [
            {
                "id": s.id,
                "kind": s.kind,
                "external_id": _mask(s.external_id),
                "version": s.version,
            }
            for s in sources
        ],
        "evidences": [
            {
                "id": e.id,
                "source_id": e.source_id,
                "locator": _mask(e.locator),
                "safe_excerpt": _mask(e.safe_excerpt),
                "content_hash": e.content_hash,
                "seq": e.seq,
                "speaker_role": e.speaker_role,
                "tool_names": list(e.tool_names_json or []),
            }
            for e in evidences
        ],
        "events": [
            {
                "id": ev.id,
                "actor": ev.actor,
                "action": ev.action,
                "occurred_at": ev.occurred_at.isoformat() if ev.occurred_at else None,
                "summary": _mask(ev.summary),
                "source_origin": ev.source_origin,
            }
            for ev in events
        ],
        "event_evidence": [
            {
                "event_id": ee.event_id,
                "evidence_id": ee.evidence_id,
                "relation_status": ee.relation_status,
            }
            for ee in ev_links
        ],
        "decisions": [
            {
                "id": d.id,
                "problem": _mask(d.problem),
                "alternatives": [_mask(str(a)) for a in (d.alternatives or [])],
                "constraints": [_mask(str(c)) for c in (d.constraints or [])],
                "decision": _mask(d.decision),
                "state": d.state,
                "previous_id": d.previous_id,
            }
            for d in decisions
        ],
        "decision_events": [
            {
                "decision_id": de.decision_id,
                "event_id": de.event_id,
                "relation_type": de.relation_type,
                "status": de.status,
            }
            for de in dec_links
        ],
        "claims": [
            {
                "id": c.id,
                "statement": _mask(c.statement),
                "verification_status": c.verification_status,
                "uncertainty_reason": _mask(c.uncertainty_reason)
                if c.uncertainty_reason
                else None,
                "decision_id": c.decision_id,
                "claim_kind": c.claim_kind,
            }
            for c in claims
        ],
        "claim_evidence": [
            {"claim_id": ce.claim_id, "evidence_id": ce.evidence_id}
            for ce in claim_links
        ],
        "reviews": [
            {
                "id": r.id,
                "claim_id": r.claim_id,
                "event_id": r.event_id,
                "review_status": r.review_status,
                "user_statement": _mask(r.user_statement),
            }
            for r in reviews
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "sources": len(sources),
        "evidences": len(evidences),
        "events": len(events),
        "decisions": len(decisions),
        "claims": len(claims),
        "reviews": len(reviews),
    }


def load_demo_seed_into_db(db: Session, seed_path: Path) -> dict[str, int]:
    """Idempotently load a pre-analyzed demo seed JSON into DB (read-only on seed file)."""
    raw = json.loads(seed_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != SEED_SCHEMA_VERSION:
        raise ValueError("Unsupported demo seed schema_version.")

    proj_data = raw["project"]
    project_id = str(proj_data["id"])
    if db.get(Project, project_id) is not None:
        return {"loaded": 0, "skipped_existing": 1}

    db.add(
        Project(
            id=project_id,
            name=str(proj_data["name"]),
            source_type=str(proj_data["source_type"]),
            repository_ref=str(proj_data["repository_ref"]),
            baseline_commit=str(proj_data["baseline_commit"]),
            allowed_scope=list(proj_data.get("allowed_scope", [])),
            consent_scope=str(proj_data.get("consent_scope", "masked_minimal_excerpt")),
            visibility="demo",
        )
    )
    db.flush()

    for s in raw.get("sources", []):
        db.add(
            Source(
                id=str(s["id"]),
                project_id=project_id,
                kind=str(s["kind"]),
                external_id=str(s["external_id"]),
                version=str(s["version"]),
            )
        )
    db.flush()

    for e in raw.get("evidences", []):
        db.add(
            Evidence(
                id=str(e["id"]),
                project_id=project_id,
                source_id=str(e["source_id"]),
                locator=str(e["locator"]),
                safe_excerpt=str(e["safe_excerpt"]),
                content_hash=(
                    str(e["content_hash"]) if e.get("content_hash") is not None else None
                ),
                seq=int(e.get("seq", 0)),
                speaker_role=str(e.get("speaker_role", "unknown")),
                tool_names_json=list(e.get("tool_names") or []),
            )
        )
    db.flush()

    for ev in raw.get("events", []):
        occurred = (
            datetime.fromisoformat(ev["occurred_at"]) if ev.get("occurred_at") else None
        )
        db.add(
            DevelopmentEvent(
                id=str(ev["id"]),
                project_id=project_id,
                actor=str(ev["actor"]),
                action=str(ev["action"]),
                occurred_at=occurred,
                summary=str(ev["summary"]),
                source_origin=str(ev.get("source_origin", "server_llm")),
            )
        )
    db.flush()

    for ee in raw.get("event_evidence", []):
        db.add(
            EventEvidence(
                project_id=project_id,
                event_id=str(ee["event_id"]),
                evidence_id=str(ee["evidence_id"]),
                relation_status=str(ee.get("relation_status", "supports")),
            )
        )

    for d in raw.get("decisions", []):
        db.add(
            DecisionRecord(
                id=str(d["id"]),
                project_id=project_id,
                problem=str(d["problem"]),
                alternatives=list(d.get("alternatives", [])),
                constraints=list(d.get("constraints", [])),
                decision=str(d["decision"]),
                state=str(d["state"]),
                previous_id=d.get("previous_id"),
            )
        )
    db.flush()

    for de in raw.get("decision_events", []):
        db.add(
            DecisionEvent(
                project_id=project_id,
                decision_id=str(de["decision_id"]),
                event_id=str(de["event_id"]),
                relation_type=str(de["relation_type"]),
                status=str(de["status"]),
            )
        )

    for c in raw.get("claims", []):
        db.add(
            Claim(
                id=str(c["id"]),
                project_id=project_id,
                statement=str(c["statement"]),
                verification_status=(
                    normalize_verification_status(str(c["verification_status"]))[0]
                    or str(c["verification_status"])
                ),
                uncertainty_reason=c.get("uncertainty_reason"),
                decision_id=c.get("decision_id"),
                claim_kind=str(
                    c.get("claim_kind")
                    or (
                        "decision"
                        if c.get("decision_id") or str(c["statement"]).startswith("[결정]")
                        else "summary"
                    )
                ),
            )
        )
    db.flush()

    for ce in raw.get("claim_evidence", []):
        db.add(
            ClaimEvidence(
                project_id=project_id,
                claim_id=str(ce["claim_id"]),
                evidence_id=str(ce["evidence_id"]),
            )
        )

    for r in raw.get("reviews", []):
        db.add(
            Review(
                id=str(r["id"]),
                project_id=project_id,
                claim_id=r.get("claim_id"),
                event_id=r.get("event_id"),
                review_status=str(r["review_status"]),
                user_statement=str(r["user_statement"]),
            )
        )

    db.commit()
    return {
        "loaded": 1,
        "evidences": len(raw.get("evidences", [])),
        "claims": len(raw.get("claims", [])),
    }
