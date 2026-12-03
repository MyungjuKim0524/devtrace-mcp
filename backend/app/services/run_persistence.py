"""Persist investigation outcomes (events, evidence links, decisions, claim) — shared by the
local `POST p/runs` API and `scripts/build_demo_seed.py` (TC-05a/TC-05b, ADR-018).

Before this module the seed builder ran the investigation and discarded its result, so
demo seeds had no events, claims or decisions. Both paths now persist through here.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

if TYPE_CHECKING:
    from app.agent.investigation_loop import InvestigationResult

from app.agent.event_extractor import ExtractedEvent
from app.db.models import (
    Claim,
    ClaimEvidence,
    DecisionEvent,
    DecisionRecord,
    DevelopmentEvent,
    EventEvidence,
    Evidence,
)
from app.security.masking import mask_sensitive_text
from app.services.evidence_verifier import (
    resolve_verified_claim_evidence,
    verify_evidence_references,
)

DEFAULT_EXCERPT_CHARS = 4000
PER_MESSAGE_CHARS = 300

# Event action -> relation to the surrounding decision (TC-05b).
_CONTEXT_PROBLEM = {"REQUEST", "CHALLENGE"}
_CONTEXT_ALTERNATIVE = {"PROPOSE", "COMPARE"}
_CONTEXT_CONSTRAINT = {"CONSTRAIN"}
_FOLLOWUP_RELATION = {
    "APPROVE": "approved_by",
    "REJECT": "rejected_by",
    "IMPLEMENT": "implemented_by",
    "VERIFY": "verified_by",
}


@dataclass(frozen=True)
class ExcerptWindow:
    """Contiguous message-aligned excerpt window for sequential LLM extraction (TC-24/TC-26)."""

    excerpt: str
    message_count: int
    evidence_ids: list[str] = field(default_factory=list)


def _build_windows_with_ids(
    items: Iterable[tuple[str, str, str | None]],
    *,
    max_chars: int = DEFAULT_EXCERPT_CHARS,
    per_item_chars: int = PER_MESSAGE_CHARS,
) -> list[ExcerptWindow]:
    if max_chars <= 0:
        return []
    windows: list[ExcerptWindow] = []
    current_lines: list[str] = []
    current_ids: list[str] = []
    used = 0
    for locator, text, evidence_id in items:
        body = " ".join(mask_sensitive_text(text or "").split())[:per_item_chars]
        if not body:
            continue
        line = f"[{locator}] {body}"
        sep_len = 1 if current_lines else 0
        if current_lines and used + sep_len + len(line) > max_chars:
            windows.append(
                ExcerptWindow(
                    excerpt="\n".join(current_lines),
                    message_count=len(current_lines),
                    evidence_ids=list(current_ids),
                )
            )
            current_lines = []
            current_ids = []
            used = 0
            sep_len = 0
        item_line = line[:max_chars] if not current_lines and len(line) > max_chars else line
        current_lines.append(item_line)
        if evidence_id is not None:
            current_ids.append(evidence_id)
        used += sep_len + len(item_line)

    if current_lines:
        windows.append(
            ExcerptWindow(
                excerpt="\n".join(current_lines),
                message_count=len(current_lines),
                evidence_ids=list(current_ids),
            )
        )
    return windows


def build_locator_excerpt_windows(
    items: Iterable[tuple[str, str]],
    *,
    max_chars: int = DEFAULT_EXCERPT_CHARS,
    per_item_chars: int = PER_MESSAGE_CHARS,
) -> list[ExcerptWindow]:
    """Split masked `[locator] text` lines into contiguous windows <= max_chars.

    Window boundaries always fall between messages (never mid-message). Each individual
    message body is truncated to `per_item_chars` as in `build_locator_excerpt`.
    """
    return _build_windows_with_ids(
        ((loc, txt, None) for loc, txt in items),
        max_chars=max_chars,
        per_item_chars=per_item_chars,
    )


def build_unanalyzed_locator_windows(
    db: Session,
    *,
    project_id: str,
    max_chars: int = DEFAULT_EXCERPT_CHARS,
    per_item_chars: int = PER_MESSAGE_CHARS,
) -> list[ExcerptWindow]:
    """Build ordered excerpt windows from unanalyzed Evidence rows (`analyzed_run_id IS NULL`)."""
    rows = db.execute(
        select(Evidence.id, Evidence.locator, Evidence.safe_excerpt)
        .where(Evidence.project_id == project_id, Evidence.analyzed_run_id.is_(None))
        .order_by(Evidence.seq.asc(), Evidence.id.asc())
    ).all()
    return _build_windows_with_ids(
        ((r.locator, r.safe_excerpt or "", r.id) for r in rows),
        max_chars=max_chars,
        per_item_chars=per_item_chars,
    )


def count_project_evidence_analysis(db: Session, project_id: str) -> dict[str, int]:
    """Return total, analyzed, and unanalyzed Evidence counts for a project (TC-26)."""
    total = (
        db.scalar(
            select(func.count()).select_from(Evidence).where(Evidence.project_id == project_id)
        )
        or 0
    )
    analyzed = (
        db.scalar(
            select(func.count())
            .select_from(Evidence)
            .where(Evidence.project_id == project_id, Evidence.analyzed_run_id.is_not(None))
        )
        or 0
    )
    return {
        "total_messages": int(total),
        "analyzed_messages": int(analyzed),
        "unanalyzed_messages": int(total - analyzed),
    }


def build_locator_excerpt(
    items: Iterable[tuple[str, str]],
    *,
    max_chars: int = DEFAULT_EXCERPT_CHARS,
    per_item_chars: int = PER_MESSAGE_CHARS,
) -> str:
    """Join masked `[locator] text` lines up to max_chars so the LLM can cite real locators.

    The extraction prompt requires events to cite provided locators; excerpts without
    locators made every extracted event unverifiable (TC-05a).
    """
    lines: list[str] = []
    used = 0
    for locator, text in items:
        body = " ".join(mask_sensitive_text(text or "").split())[:per_item_chars]
        if not body:
            continue
        line = f"[{locator}] {body}"
        if used + len(line) + 1 > max_chars:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def _verified_ids_by_locator(
    db: Session, *, project_id: str, baseline_commit: str, locators: list[str]
) -> dict[str, str]:
    """Map cited locators to evidence ids in this project that pass reference checks."""
    wanted = list(dict.fromkeys(loc for loc in locators if loc))
    if not wanted:
        return {}
    rows = db.execute(
        select(Evidence.id, Evidence.locator).where(
            Evidence.project_id == project_id, Evidence.locator.in_(wanted)
        )
    ).all()
    if not rows:
        return {}
    check = verify_evidence_references(
        db,
        project_id=project_id,
        baseline_commit=baseline_commit,
        evidence_ids=[r.id for r in rows],
    )
    ok = set(check.verified_evidence_ids)
    return {r.locator: r.id for r in rows if r.id in ok}


@dataclass
class _DecisionDraft:
    problem: str
    decision: str
    state: str
    alternatives: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    previous_index: int | None = None
    # (event index, relation_type)
    links: list[tuple[int, str]] = field(default_factory=list)


def derive_decisions(events: list[ExtractedEvent], *, goal: str) -> list[_DecisionDraft]:
    """Deterministically group extracted events into decision drafts (ADR-018 B(a)).

    DECIDE opens a decision; REVISE opens one that supersedes the previous decision.
    Context since the previous decision supplies problem / alternatives / constraints;
    APPROVE / REJECT / IMPLEMENT / VERIFY after a decision attach to it.
    """
    drafts: list[_DecisionDraft] = []
    pending: list[int] = []  # context event indexes since the last decision
    for idx, ev in enumerate(events):
        if ev.action in {"DECIDE", "REVISE"}:
            ctx = [events[i] for i in pending]
            problem = next((e.summary for e in ctx if e.action in _CONTEXT_PROBLEM), None)
            draft = _DecisionDraft(
                problem=problem or f"조사 목표: {goal}",
                decision=ev.summary,
                state="REVISED" if ev.action == "REVISE" else "DECIDED",
                alternatives=[e.summary for e in ctx if e.action in _CONTEXT_ALTERNATIVE],
                constraints=[e.summary for e in ctx if e.action in _CONTEXT_CONSTRAINT],
                previous_index=(len(drafts) - 1) if ev.action == "REVISE" and drafts else None,
            )
            for i in pending:
                action = events[i].action
                if action in _CONTEXT_PROBLEM:
                    draft.links.append((i, "problem"))
                elif action in _CONTEXT_ALTERNATIVE:
                    draft.links.append((i, "alternative"))
                elif action in _CONTEXT_CONSTRAINT:
                    draft.links.append((i, "constraint"))
            draft.links.append((idx, "revised_by" if ev.action == "REVISE" else "decided_by"))
            drafts.append(draft)
            pending = []
        elif ev.action in _FOLLOWUP_RELATION and drafts:
            drafts[-1].links.append((idx, _FOLLOWUP_RELATION[ev.action]))
        else:
            pending.append(idx)
    return drafts


def persist_investigation_outcome(
    db: Session,
    *,
    project_id: str,
    baseline_commit: str,
    goal: str,
    result: InvestigationResult,
) -> dict[str, object]:
    """Store events (+verified evidence links), derived decisions and the goal claim.

    Caller commits. Returns ids/counts for reporting.
    """
    event_ids: list[str] = []
    verified_by_event: list[bool] = []
    for ev in result.events:
        event_id = uuid.uuid4().hex[:16]
        db.add(
            DevelopmentEvent(
                id=event_id,
                project_id=project_id,
                actor=ev.actor,
                action=ev.action,
                summary=mask_sensitive_text(ev.summary),
            )
        )
        db.flush()
        linked = _verified_ids_by_locator(
            db,
            project_id=project_id,
            baseline_commit=baseline_commit,
            locators=ev.evidence_locators,
        )
        for evidence_id in dict.fromkeys(linked.values()):
            db.add(
                EventEvidence(
                    project_id=project_id,
                    event_id=event_id,
                    evidence_id=evidence_id,
                    relation_status="supports",
                )
            )
        event_ids.append(event_id)
        verified_by_event.append(bool(linked))

    if result.succeeded_evidence_ids:
        db.execute(
            update(Evidence)
            .where(
                Evidence.project_id == project_id,
                Evidence.id.in_(list(dict.fromkeys(result.succeeded_evidence_ids))),
            )
            .values(analyzed_run_id=result.run_id)
        )
        db.flush()

    # TC-26 A3: Re-derive decisions across ALL project events ordered by minimum linked
    # evidence seq (events without linked evidence follow in DB order). Reviews attach only
    # to Claim/DevelopmentEvent, so they are preserved.
    db.execute(delete(DecisionEvent).where(DecisionEvent.project_id == project_id))
    db.execute(delete(DecisionRecord).where(DecisionRecord.project_id == project_id))
    db.flush()

    all_dev_events = db.scalars(
        select(DevelopmentEvent).where(DevelopmentEvent.project_id == project_id)
    ).all()
    min_seq_rows = db.execute(
        select(EventEvidence.event_id, func.min(Evidence.seq))
        .join(
            Evidence,
            (EventEvidence.project_id == Evidence.project_id)
            & (EventEvidence.evidence_id == Evidence.id),
        )
        .where(EventEvidence.project_id == project_id)
        .group_by(EventEvidence.event_id)
    ).all()
    min_seq_by_event: dict[str, int] = {
        eid: int(seq) for eid, seq in min_seq_rows if seq is not None
    }
    # If an unlinked event appears between two linked events in DB insertion order
    # (e.g. an unverified PROPOSE between REQUEST and DECIDE in the same run), keep its
    # relative position; otherwise place unlinked events after linked events in DB order.
    has_later_linked = False
    following_linked: list[bool] = [False] * len(all_dev_events)
    for i in range(len(all_dev_events) - 1, -1, -1):
        following_linked[i] = has_later_linked
        if all_dev_events[i].id in min_seq_by_event:
            has_later_linked = True

    sort_keys: dict[str, tuple[int, int, int]] = {}
    last_linked_seq: int | None = None
    for idx, ev in enumerate(all_dev_events):
        if ev.id in min_seq_by_event:
            seq_val = min_seq_by_event[ev.id]
            last_linked_seq = seq_val
            sort_keys[ev.id] = (0, seq_val, idx)
        elif last_linked_seq is not None and following_linked[idx]:
            sort_keys[ev.id] = (0, last_linked_seq, idx)
        else:
            sort_keys[ev.id] = (1, idx, idx)

    ordered_dev_events = sorted(all_dev_events, key=lambda ev: sort_keys[ev.id])
    derive_input = [
        ExtractedEvent(
            actor=ev.actor,  # type: ignore[arg-type]
            action=ev.action,  # type: ignore[arg-type]
            summary=ev.summary,
            evidence_locators=["linked"] if ev.id in min_seq_by_event else ["unlinked"],
        )
        for ev in ordered_dev_events
    ]

    decision_ids: list[str] = []
    for draft in derive_decisions(derive_input, goal=goal):
        decision_id = uuid.uuid4().hex[:16]
        db.add(
            DecisionRecord(
                id=decision_id,
                project_id=project_id,
                problem=mask_sensitive_text(draft.problem),
                alternatives=[mask_sensitive_text(a) for a in draft.alternatives],
                constraints=[mask_sensitive_text(c) for c in draft.constraints],
                decision=mask_sensitive_text(draft.decision),
                state=draft.state,
                previous_id=(
                    decision_ids[draft.previous_index]
                    if draft.previous_index is not None
                    else None
                ),
            )
        )
        db.flush()
        for event_index, relation in dict.fromkeys(draft.links):
            target_ev = ordered_dev_events[event_index]
            db.add(
                DecisionEvent(
                    project_id=project_id,
                    decision_id=decision_id,
                    event_id=target_ev.id,
                    relation_type=relation,
                    # Honest label: only events whose cited evidence passed reference
                    # verification are marked observed (C04).
                    status=(
                        "DIRECT_OBSERVED" if target_ev.id in min_seq_by_event else "UNDETERMINED"
                    ),
                )
            )
        decision_ids.append(decision_id)

    claim_id: str | None = None
    linked_claim_evidence: list[str] = []
    if result.verification is not None:
        claim_id = uuid.uuid4().hex[:16]
        db.add(
            Claim(
                id=claim_id,
                project_id=project_id,
                statement=mask_sensitive_text(goal),
                verification_status=result.verification.verification_status,
                uncertainty_reason=result.verification.uncertainty_reason,
                created_run_id=result.run_id,
            )
        )
        db.flush()
        # ADR-017 / T01-24: link only evidence cited by extracted events that passes
        # reference verification; UNDETERMINED claims carry their reason, not links.
        linked_claim_evidence = resolve_verified_claim_evidence(
            db,
            project_id=project_id,
            baseline_commit=baseline_commit,
            verification_status=result.verification.verification_status,
            evidence_locators=[loc for ev in result.events for loc in ev.evidence_locators],
        )
        for evidence_id in linked_claim_evidence:
            db.add(
                ClaimEvidence(
                    project_id=project_id,
                    claim_id=claim_id,
                    evidence_id=evidence_id,
                    relation_status="supports",
                )
            )

    return {
        "event_count": len(event_ids),
        "events_with_verified_evidence": sum(verified_by_event),
        "decision_count": len(decision_ids),
        "claim_id": claim_id,
        "claim_evidence_count": len(linked_claim_evidence),
    }
