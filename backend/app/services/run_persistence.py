"""Persist investigation outcomes (events, evidence links, decisions, claim) — shared by the
local `POST p/runs` API and `scripts/build_demo_seed.py` (TC-05a/TC-05b, ADR-018).

Before this module the seed builder ran the investigation and discarded its result, so
demo seeds had no events, claims or decisions. Both paths now persist through here.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

if TYPE_CHECKING:
    from app.agent.investigation_loop import InvestigationResult

from app.agent.event_extractor import ExtractedEvent
from app.agent.semantic_verifier import verify_claim_semantics
from app.db.models import (
    Claim,
    ClaimEvidence,
    DecisionEvent,
    DecisionRecord,
    DevelopmentEvent,
    EventEvidence,
    Evidence,
    Review,
    Source,
)
from app.domain.code_paths import extract_path_candidates, is_test_path
from app.domain.source_kinds import (
    CONVERSATION_LOG_KINDS,
    GIT_CODE_KINDS,
    SOURCE_GROUP_GIT_CODE,
    SOURCE_KIND_GIT_CODE,
    SOURCE_KIND_GIT_COMMIT,
    source_independence_group,
)
from app.domain.tool_kinds import tool_call_lifts_cap
from app.security.masking import mask_sensitive_text
from app.services.event_ordering import order_events_by_log_seq
from app.services.event_validation import (
    reason_code_base,
    validate_event_against_evidence,
)
from app.services.evidence_verifier import (
    resolve_verified_claim_evidence,
    verify_evidence_references,
)
from app.tools.git_runner import GitRunnerError
from app.tools.git_tools import get_commit_history, get_git_diff, get_repository_tree
from app.tools.scope_guard import ToolScopeContext, ToolScopeError

DEFAULT_EXCERPT_CHARS = 4000
# Same default as Settings.builder_event_summary_max_chars (callers pass the setting).
DEFAULT_EVENT_SUMMARY_MAX_CHARS = 300
# Same default as Settings.crosscheck_commit_range (TC-56).
DEFAULT_CROSSCHECK_COMMIT_RANGE = 20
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
    exclude_evidence_ids: Iterable[str] | None = None,
) -> list[ExcerptWindow]:
    """Build ordered excerpt windows from unanalyzed conversation-log Evidence rows."""
    stmt = (
        select(Evidence.id, Evidence.locator, Evidence.safe_excerpt)
        .join(
            Source,
            (Evidence.project_id == Source.project_id) & (Evidence.source_id == Source.id),
        )
        .where(
            Evidence.project_id == project_id,
            Evidence.analyzed_run_id.is_(None),
            Source.kind.in_(CONVERSATION_LOG_KINDS),
        )
    )
    excluded = list(dict.fromkeys(eid for eid in (exclude_evidence_ids or ()) if eid))
    if excluded:
        stmt = stmt.where(Evidence.id.notin_(excluded))
    rows = db.execute(stmt.order_by(Evidence.seq.asc(), Evidence.id.asc())).all()
    return _build_windows_with_ids(
        ((r.locator, r.safe_excerpt or "", r.id) for r in rows),
        max_chars=max_chars,
        per_item_chars=per_item_chars,
    )


def is_analyzable_excerpt(safe_excerpt: str | None) -> bool:
    """True if a stored log excerpt has a body that can join an extraction window (TC-48).

    Mirrors `_build_windows_with_ids`, which skips messages whose masked body is blank.
    Messages with neither body nor tool calls (e.g. thinking-only) are stored for locator/seq
    continuity but are "not analyzable" and excluded from `unanalyzed_messages`.
    """
    return bool((safe_excerpt or "").split())


def count_project_evidence_analysis(db: Session, project_id: str) -> dict[str, int]:
    """Return conversation-log Evidence analysis counts (TC-26, TC-48).

    total = analyzed + unanalyzed + not_analyzable. `unanalyzed_messages` counts only rows
    that can still enter a window; blank rows are reported as `not_analyzable_messages`.
    """
    rows = db.execute(
        select(Evidence.analyzed_run_id, Evidence.safe_excerpt)
        .join(
            Source,
            (Evidence.project_id == Source.project_id) & (Evidence.source_id == Source.id),
        )
        .where(
            Evidence.project_id == project_id,
            Source.kind.in_(CONVERSATION_LOG_KINDS),
        )
    ).all()
    total = len(rows)
    analyzed = sum(1 for r in rows if r.analyzed_run_id is not None)
    not_analyzable = sum(
        1 for r in rows if r.analyzed_run_id is None and not is_analyzable_excerpt(r.safe_excerpt)
    )
    return {
        "total_messages": total,
        "analyzed_messages": analyzed,
        "unanalyzed_messages": total - analyzed - not_analyzable,
        "not_analyzable_messages": not_analyzable,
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


def _first_log_evidence_speaker(
    db: Session, *, project_id: str, locators: Sequence[str], linked: dict[str, str]
) -> tuple[bool, str | None]:
    """Speaker of the first verified conversation-log evidence in citation order (TC-55).

    Returns (found, speaker_role). Code/document citations are skipped: the speaker rule only
    applies to conversation messages.
    """
    ordered_ids = [linked[loc] for loc in dict.fromkeys(locators) if loc in linked]
    if not ordered_ids:
        return False, None
    rows = db.execute(
        select(Evidence.id, Evidence.speaker_role)
        .join(
            Source,
            (Evidence.project_id == Source.project_id) & (Evidence.source_id == Source.id),
        )
        .where(
            Evidence.project_id == project_id,
            Evidence.id.in_(ordered_ids),
            Source.kind.in_(CONVERSATION_LOG_KINDS),
        )
    ).all()
    speaker_by_id = {r.id: r.speaker_role for r in rows}
    for eid in ordered_ids:
        if eid in speaker_by_id:
            return True, speaker_by_id[eid]
    return False, None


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


@dataclass
class EventLinkFacts:
    """Facts about the Evidence linked to a set of events (TC-49 shared judgment input)."""

    locators_by_event: dict[str, list[str]] = field(default_factory=dict)
    tool_names_by_event: dict[str, list[str]] = field(default_factory=dict)
    speaker_roles_by_event: dict[str, set[str]] = field(default_factory=dict)
    source_groups: set[str] = field(default_factory=set)
    has_code_evidence: bool = False


def collect_event_link_facts(
    db: Session, *, project_id: str, event_ids: Sequence[str]
) -> EventLinkFacts:
    """Collect locators, tool kinds, speaker roles and TC-28 source groups per event."""
    facts = EventLinkFacts()
    ids = list(dict.fromkeys(event_ids))
    if not ids:
        return facts
    rows = db.execute(
        select(
            EventEvidence.event_id,
            Evidence.locator,
            Evidence.tool_names_json,
            Evidence.speaker_role,
            Source.kind,
        )
        .join(
            Evidence,
            (EventEvidence.project_id == Evidence.project_id)
            & (EventEvidence.evidence_id == Evidence.id),
        )
        .join(
            Source,
            (Evidence.project_id == Source.project_id) & (Evidence.source_id == Source.id),
        )
        .where(EventEvidence.project_id == project_id, EventEvidence.event_id.in_(ids))
    ).all()
    for eid, loc, tools, speaker, kind in rows:
        facts.locators_by_event.setdefault(eid, []).append(loc)
        facts.tool_names_by_event.setdefault(eid, []).extend(list(tools or []))
        facts.speaker_roles_by_event.setdefault(eid, set()).add(speaker or "unknown")
        group = source_independence_group(kind)
        if group is not None:
            facts.source_groups.add(group)
        if kind in GIT_CODE_KINDS:
            facts.has_code_evidence = True
    return facts


def compute_has_code_or_tool_evidence(
    events: Sequence[DevelopmentEvent],
    *,
    link_facts: EventLinkFacts,
    has_code_source: bool,
) -> bool:
    """Return True if the IMPLEMENT/VERIFY `UNDETERMINED` cap is lifted (TC-34 (5), TC-49).

    With code evidence every event is lifted. Otherwise each IMPLEMENT/VERIFY event needs a
    matching tool kind on its own cited message (domain/tool_kinds: edit -> IMPLEMENT,
    exec or tool-output speaker -> VERIFY). Read-type and unclassified tools never lift.
    Without IMPLEMENT/VERIFY events the result is `has_code_source` (DIRECT_OBSERVED gate).
    """
    impl_verify = [e for e in events if e.action in {"IMPLEMENT", "VERIFY"}]
    if not impl_verify:
        return has_code_source
    if has_code_source:
        return True

    def _lifted(ev: DevelopmentEvent) -> bool:
        tools = link_facts.tool_names_by_event.get(ev.id, [])
        roles = link_facts.speaker_roles_by_event.get(ev.id) or {None}
        return any(
            tool_call_lifts_cap(ev.action, tool_names=tools, speaker_role=role) for role in roles
        )

    return all(_lifted(e) for e in impl_verify)


def claim_source_groups(db: Session, *, project_id: str, evidence_ids: Sequence[str]) -> set[str]:
    """TC-28 independence groups of the Evidence linked to a claim (same as verify_claim)."""
    ids = list(dict.fromkeys(evidence_ids))
    if not ids:
        return set()
    kinds = db.scalars(
        select(Source.kind)
        .join(
            Evidence,
            (Evidence.project_id == Source.project_id) & (Evidence.source_id == Source.id),
        )
        .where(Evidence.project_id == project_id, Evidence.id.in_(ids))
    ).all()
    return {g for k in kinds if (g := source_independence_group(k)) is not None}


def reconcile_status_with_linked_groups(claim: Claim, *, linked_groups: set[str]) -> None:
    """Keep a stored CORROBORATED claim consistent with its linked evidence (TC-49).

    `verify_claim` downgrades CORROBORATED when linked evidence spans < 2 source groups, so the
    server never stores a status that its own tool would reject.
    """
    if claim.verification_status != "CORROBORATED":
        return
    if len(linked_groups) >= 2 and SOURCE_GROUP_GIT_CODE in linked_groups:
        return
    claim.verification_status = "DIRECT_OBSERVED"
    claim.uncertainty_reason = (
        "연결된 근거가 독립 출처군 2개 이상(코드 포함)을 충족하지 않아 직접 관측으로 표시합니다."
    )


def _replace_unreviewed_decision_claims(db: Session, *, project_id: str) -> None:
    """Delete unreviewed decision claims; preserve reviewed ones by detaching decision_id."""
    old_decision_claims = db.scalars(
        select(Claim).where(Claim.project_id == project_id, Claim.decision_id.is_not(None))
    ).all()
    if not old_decision_claims:
        return
    reviewed_claim_ids = set(
        db.scalars(
            select(Review.claim_id).where(
                Review.project_id == project_id, Review.claim_id.is_not(None)
            )
        ).all()
    )
    unreviewed_ids: list[str] = []
    for clm in old_decision_claims:
        if clm.id in reviewed_claim_ids:
            clm.decision_id = None
        else:
            unreviewed_ids.append(clm.id)
    if unreviewed_ids:
        db.execute(
            delete(Claim).where(Claim.project_id == project_id, Claim.id.in_(unreviewed_ids))
        )
    db.flush()


def rederive_project_decisions(
    db: Session,
    *,
    project_id: str,
    goal: str,
) -> list[str]:
    """Re-derive DecisionRecord/DecisionEvent across ALL project events ordered by evidence seq."""
    _replace_unreviewed_decision_claims(db, project_id=project_id)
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
    min_seq_by_event: dict[str, int] = {
        eid: int(seq) for eid, seq in min_seq_rows if seq is not None
    }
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
                    decision_ids[draft.previous_index] if draft.previous_index is not None else None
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
                    status=(
                        "DIRECT_OBSERVED" if target_ev.id in min_seq_by_event else "UNDETERMINED"
                    ),
                )
            )
        decision_ids.append(decision_id)
    return decision_ids


def run_state_after_persist(
    state: str, termination_reason: str | None, stored_status: object
) -> tuple[str, str | None]:
    """Align a finished run's state with the STORED summary judgment (TC-55, ADR-017 change).

    The loop picks completed / awaiting_review from its in-memory judgment; persistence may
    re-judge the summary claim, so the run waits for review exactly when the stored claim is
    UNDETERMINED. Other states (failed, partial, ...) are kept.
    """
    if state not in {"completed", "awaiting_review"} or stored_status is None:
        return state, termination_reason
    if stored_status == "UNDETERMINED":
        return "awaiting_review", "awaiting_human_review"
    return "completed", "completed"


def persist_investigation_outcome(
    db: Session,
    *,
    project_id: str,
    baseline_commit: str,
    goal: str,
    result: InvestigationResult,
    repo_root: Path | None = None,
    allowed_scope: list[str] | None = None,
    summary_max_chars: int = DEFAULT_EVENT_SUMMARY_MAX_CHARS,
    crosscheck_commit_range: int = DEFAULT_CROSSCHECK_COMMIT_RANGE,
) -> dict[str, object]:
    """Store events (+verified evidence links), derived decisions and the goal claim.

    TC-55: each event whose cited locators resolve to verified conversation-log evidence is
    checked with the shared `validate_event_against_evidence` against the speaker of the FIRST
    such evidence (citation order). Failing events are not stored and are counted by reason.
    Events without verified log evidence (unverified locators, or code-only citations) keep the
    previous handling: stored without a speaker check (and without links when unverified).
    Quote grounding is not applied on this path (LLM output has no quote, ADR-024 decision 5).

    Caller commits. Returns ids/counts for reporting.
    """
    accepted_events: list[ExtractedEvent] = []
    rejected_reasons: dict[str, int] = {}
    event_ids: list[str] = []
    verified_by_event: list[bool] = []
    for ev in result.events:
        linked = _verified_ids_by_locator(
            db,
            project_id=project_id,
            baseline_commit=baseline_commit,
            locators=ev.evidence_locators,
        )
        has_log, speaker_role = _first_log_evidence_speaker(
            db, project_id=project_id, locators=ev.evidence_locators, linked=linked
        )
        if has_log:
            passed, reason = validate_event_against_evidence(
                actor=ev.actor,
                action=ev.action,
                summary=ev.summary,
                speaker_role=speaker_role,
                summary_max_chars=summary_max_chars,
            )
            if not passed:
                code = reason_code_base(reason or "REJECTED")
                rejected_reasons[code] = rejected_reasons.get(code, 0) + 1
                continue
        accepted_events.append(ev)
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
    decision_ids = rederive_project_decisions(db, project_id=project_id, goal=goal)

    claim_id: str | None = None
    linked_claim_evidence: list[str] = []
    verification = result.verification
    if verification is not None:
        # TC-55: judge the summary claim with the builder finalize rules (TC-49/TC-51): only the
        # STORED events (rejected ones excluded), their linked source groups, the cited message
        # tool kinds and code evidence LINKED to these events. A code read by the deterministic
        # plan is not evidence (ADR-017 change 2026-12-05, ADR-024 decision 6): it is neither
        # stored nor linked, so verify_claim could not re-check it.
        stored = [
            e
            for e in db.scalars(
                select(DevelopmentEvent).where(
                    DevelopmentEvent.project_id == project_id,
                    DevelopmentEvent.id.in_(event_ids),
                )
            ).all()
        ]
        stored.sort(key=lambda e: event_ids.index(e.id))
        facts = collect_event_link_facts(db, project_id=project_id, event_ids=event_ids)
        verification = verify_claim_semantics(
            events=[
                ExtractedEvent(
                    actor=e.actor,  # type: ignore[arg-type]
                    action=e.action,  # type: ignore[arg-type]
                    summary=e.summary,
                    evidence_locators=facts.locators_by_event.get(e.id) or ["unlinked"],
                )
                for e in stored
            ],
            has_code_or_test_evidence=compute_has_code_or_tool_evidence(
                stored,
                link_facts=facts,
                has_code_source=facts.has_code_evidence,
            ),
            source_groups=facts.source_groups,
            has_conflict=result.has_conflict,
        )
    if verification is not None:
        claim_id = uuid.uuid4().hex[:16]
        db.add(
            Claim(
                id=claim_id,
                project_id=project_id,
                statement=mask_sensitive_text(goal),
                verification_status=verification.verification_status,
                uncertainty_reason=verification.uncertainty_reason,
                created_run_id=result.run_id,
                claim_kind="summary",
            )
        )
        db.flush()
        # ADR-017 / T01-24: link only evidence cited by extracted events that passes
        # reference verification; UNDETERMINED claims carry their reason, not links.
        linked_claim_evidence = resolve_verified_claim_evidence(
            db,
            project_id=project_id,
            baseline_commit=baseline_commit,
            verification_status=verification.verification_status,
            evidence_locators=[loc for ev in accepted_events for loc in ev.evidence_locators],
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
        summary_claim = db.get(Claim, claim_id)
        if summary_claim is not None:
            reconcile_status_with_linked_groups(
                summary_claim,
                linked_groups=claim_source_groups(
                    db, project_id=project_id, evidence_ids=linked_claim_evidence
                ),
            )

    decision_claim_ids = generate_decision_claims(
        db,
        project_id=project_id,
        baseline_commit=baseline_commit,
        run_id=result.run_id,
        decision_ids=decision_ids,
        repo_root=repo_root,
        allowed_scope=allowed_scope,
        commit_range=crosscheck_commit_range,
    )

    return {
        "event_count": len(event_ids),
        "events_with_verified_evidence": sum(verified_by_event),
        "decision_count": len(decision_ids),
        "decision_claim_count": len(decision_claim_ids),
        "claim_id": claim_id,
        "claim_evidence_count": len(linked_claim_evidence),
        "verification_status": (
            verification.verification_status if verification is not None else None
        ),
        "rejected_event_count": sum(rejected_reasons.values()),
        "rejected_reasons": dict(sorted(rejected_reasons.items())),
    }


_COMMIT_SHA_RE = re.compile(r"\b[0-9a-fA-F]{7,40}\b")
# `git diff <empty tree> <commit> -- <path>` shows the change of the commit that added a path.
_EMPTY_TREE_SHA = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
# get_commit_history caps one call at 50 commits (git_tools); the setting allows up to 100.
_HISTORY_CALL_CAP = 50


@dataclass
class RepoCrosscheckCache:
    """Per-run cache shared across decisions (TC-56): directory listings and recent history
    are fetched once. Their tool calls still count against the budget of the decision that
    fetched them.

    Listings are per parent directory of a candidate ("" = repository root files only), not
    one root tree: a single `get_repository_tree` call returns at most 200 files in path order,
    which on the demo repository (285 files, docs/ 174) left only 2 of src/ 82 files visible.
    `None` marks a directory whose listing failed.
    """

    dir_files: dict[str, list[str] | None] = field(default_factory=dict)
    recent_commits: list[dict[str, str]] | None = None
    history_failed: bool = False


@dataclass
class _CrosscheckResult:
    confirmed_locators: list[str] = field(default_factory=list)
    tool_calls: int = 0
    effective_range: int = 0


def _get_or_create_git_code_source(
    db: Session, *, project_id: str, baseline_commit: str, kind: str = SOURCE_KIND_GIT_CODE
) -> Source:
    existing = db.scalar(
        select(Source)
        .where(
            Source.project_id == project_id,
            Source.kind == kind,
            Source.version == baseline_commit,
        )
        .limit(1)
    )
    if existing is not None:
        return existing
    # (project_id, external_id, version) is unique, so commit evidence gets its own external_id.
    external_id = (
        f"repo:{project_id}" if kind == SOURCE_KIND_GIT_CODE else f"repo-commits:{project_id}"
    )
    src = Source(
        id=f"src-{uuid.uuid4().hex[:12]}",
        project_id=project_id,
        kind=kind,
        external_id=external_id,
        version=baseline_commit,
    )
    db.add(src)
    db.flush()
    return src


def _record_code_evidence(
    db: Session,
    *,
    project_id: str,
    baseline_commit: str,
    locator: str,
    excerpt: str,
    kind: str = SOURCE_KIND_GIT_CODE,
) -> tuple[str, str]:
    existing = db.execute(
        select(Evidence.locator, Evidence.id)
        .where(Evidence.project_id == project_id, Evidence.locator == locator)
        .limit(1)
    ).first()
    if existing is not None:
        return str(existing[0]), str(existing[1])
    src = _get_or_create_git_code_source(
        db, project_id=project_id, baseline_commit=baseline_commit, kind=kind
    )
    masked = mask_sensitive_text(excerpt)[:400]
    ev_id = f"ev-{uuid.uuid4().hex[:12]}"
    db.add(
        Evidence(
            id=ev_id,
            project_id=project_id,
            source_id=src.id,
            locator=locator,
            safe_excerpt=masked,
            content_hash=hashlib.sha256(f"{locator}:{masked}".encode()).hexdigest()[:16],
        )
    )
    db.flush()
    return locator, ev_id


def _link_event_code_evidence(
    db: Session,
    *,
    project_id: str,
    event_ids: Sequence[str],
    evidence_id: str,
) -> None:
    if not event_ids:
        return
    existing = set(
        db.scalars(
            select(EventEvidence.event_id).where(
                EventEvidence.project_id == project_id,
                EventEvidence.evidence_id == evidence_id,
                EventEvidence.event_id.in_(list(event_ids)),
            )
        ).all()
    )
    for eid in dict.fromkeys(event_ids):
        if eid not in existing:
            db.add(
                EventEvidence(
                    project_id=project_id,
                    event_id=eid,
                    evidence_id=evidence_id,
                    relation_status="supports",
                )
            )
    db.flush()


def _candidate_dir(candidate: str) -> str:
    """Parent directory whose listing proves the candidate exists ("" = root)."""
    return candidate.rsplit("/", 1)[0] if "/" in candidate else ""


def _crosscheck_decision_against_repo(
    db: Session,
    *,
    project_id: str,
    repo_root: Path,
    baseline_commit: str,
    allowed_scope: list[str],
    dec_events: Sequence[DevelopmentEvent],
    commit_range: int = DEFAULT_CROSSCHECK_COMMIT_RANGE,
    cache: RepoCrosscheckCache | None = None,
    max_tool_calls: int = 4,
) -> _CrosscheckResult:
    """Deterministically confirm IMPLEMENT/VERIFY events against a linked repo (TC-33, TC-56).

    Only server-verified quotes and stored excerpts are scanned (never builder summaries).
    Code evidence is registered only for a real change inside the recent `commit_range`:
    - path: the path is in the baseline tree, a commit in range changed it, and its diff was
      read -> `diff:<sha7>:<masked path>` (git_code). Linked to IMPLEMENT events mentioning the
      path, and to VERIFY events only for test paths.
    - SHA: a mentioned SHA matches a commit in range -> `commit:<sha7>` (git_commit), linked to
      the IMPLEMENT/VERIFY events mentioning it.
    File existence (read_code) is never evidence; quoting file content is TC-35's job
    (read_repo_file + verify_claim support_quotes).
    """
    out = _CrosscheckResult()
    impl_verify = [e for e in dec_events if e.action in {"IMPLEMENT", "VERIFY"}]
    if not impl_verify or not repo_root.is_dir() or baseline_commit == "0" * 40:
        return out
    cache = cache if cache is not None else RepoCrosscheckCache()
    effective_range = max(1, min(commit_range, _HISTORY_CALL_CAP))

    impl_ids = [e.id for e in impl_verify]
    linked_excerpt_rows = db.execute(
        select(EventEvidence.event_id, Evidence.safe_excerpt)
        .join(
            Evidence,
            (EventEvidence.project_id == Evidence.project_id)
            & (EventEvidence.evidence_id == Evidence.id),
        )
        .where(
            EventEvidence.project_id == project_id,
            EventEvidence.event_id.in_(impl_ids),
        )
    ).all()
    excerpts_by_ev: dict[str, list[str]] = {}
    for eid, excerpt in linked_excerpt_rows:
        if excerpt:
            excerpts_by_ev.setdefault(eid, []).append(excerpt)

    cand_paths: list[str] = []
    ev_cands: dict[str, set[str]] = {}
    ev_shas: dict[str, set[str]] = {}
    for ev in impl_verify:
        blob = "\n".join([ev.quote_text or "", *excerpts_by_ev.get(ev.id, [])])
        cands = extract_path_candidates(blob)
        ev_cands[ev.id] = set(cands)
        cand_paths.extend(c for c in cands if c not in cand_paths)
        ev_shas[ev.id] = {sha.lower() for sha in _COMMIT_SHA_RE.findall(blob)}
    any_sha = any(ev_shas.values())
    if not cand_paths and not any_sha:
        return out  # e.g. only "1.2.3" / "e.g." / domains: no tool budget spent

    ctx = ToolScopeContext(
        project_id=project_id,
        repo_root=repo_root,
        baseline_commit=baseline_commit,
        allowed_scope=allowed_scope,
    )

    def _spend(n: int = 1) -> bool:
        if out.tool_calls + n > max_tool_calls:
            return False
        out.tool_calls += n
        return True

    # 1) Candidate paths must exist in the baseline tree: list the candidate's own parent
    #    directory (exact match only; listings cached across decisions, counted in budget).
    #    Only candidates that could become evidence for some event are looked up.
    ev_paths: dict[str, set[str]] = {ev.id: set() for ev in impl_verify}
    existing_paths: list[str] = []

    def _eligible(cand: str) -> bool:
        test_path = is_test_path(cand)
        return any(
            cand in ev_cands[ev.id] and (ev.action == "IMPLEMENT" or test_path)
            for ev in impl_verify
        )

    for cand in [c for c in cand_paths if _eligible(c)]:
        directory = _candidate_dir(cand)
        if directory not in cache.dir_files:
            if not _spend():
                break
            try:
                listing = get_repository_tree(
                    ctx, path=directory, depth=1 if not directory else 64, limit=200
                )
                cache.dir_files[directory] = [str(f) for f in listing.get("files", [])]  # type: ignore[union-attr]
            except (ToolScopeError, GitRunnerError, OSError):
                cache.dir_files[directory] = None
        if cand in set(cache.dir_files.get(directory) or []):
            existing_paths.append(cand)
            for ev in impl_verify:
                if cand in ev_cands[ev.id]:
                    ev_paths[ev.id].add(cand)

    def _path_targets(path: str) -> list[str]:
        test_path = is_test_path(path)
        return [
            ev.id
            for ev in impl_verify
            if path in ev_paths[ev.id] and (ev.action == "IMPLEMENT" or test_path)
        ]

    existing_paths = [p for p in existing_paths if _path_targets(p)]
    if not existing_paths and not any_sha:
        return out

    # 2) Recent commits up to the baseline (cached): the confirmation range.
    if cache.recent_commits is None and not cache.history_failed:
        if not _spend():
            return out
        try:
            hist = get_commit_history(ctx, limit=effective_range)
            cache.recent_commits = list(hist.get("commits") or [])  # type: ignore[arg-type]
        except (ToolScopeError, GitRunnerError, OSError):
            cache.history_failed = True
    recent = list(cache.recent_commits or [])[:effective_range]
    out.effective_range = effective_range
    recent_shas = [str(c.get("commit") or "").lower() for c in recent]
    recent_set = set(recent_shas)
    if not recent_shas:
        return out

    # 3) Commit SHAs mentioned in quotes/excerpts that fall inside the range (no extra call).
    for idx, full in enumerate(recent_shas):
        mentioning = [
            ev.id for ev in impl_verify if any(full.startswith(s) for s in ev_shas[ev.id])
        ]
        if not mentioning:
            continue
        loc = f"commit:{full[:7]}"
        subject = str(recent[idx].get("subject") or "")
        _, ev_id = _record_code_evidence(
            db,
            project_id=project_id,
            baseline_commit=baseline_commit,
            locator=loc,
            excerpt=f"commit {full[:7]} {subject}".strip(),
            kind=SOURCE_KIND_GIT_COMMIT,
        )
        _link_event_code_evidence(
            db, project_id=project_id, event_ids=mentioning, evidence_id=ev_id
        )
        out.confirmed_locators.append(loc)

    # 4) Paths: a commit in range changed the path, and its diff is read.
    history_limit = min(effective_range + 1, _HISTORY_CALL_CAP)
    for path in existing_paths:
        if not _spend(2):
            break
        try:
            path_hist = [
                str(c.get("commit") or "").lower()
                for c in (
                    get_commit_history(ctx, path=path, limit=history_limit).get("commits") or []
                )  # type: ignore[union-attr]
            ]
        except (ToolScopeError, GitRunnerError, OSError):
            out.tool_calls -= 1  # the diff call was not made
            continue
        touching = [i for i, sha in enumerate(path_hist) if sha in recent_set]
        if not touching:
            out.tool_calls -= 1  # exists but unchanged in range: no diff, no evidence
            continue
        t_idx = touching[0]
        target = path_hist[t_idx]
        if t_idx + 1 < len(path_hist):
            base = path_hist[t_idx + 1]
        elif len(path_hist) < history_limit:
            base = _EMPTY_TREE_SHA  # the commit that added the path
        else:
            out.tool_calls -= 1  # previous change is beyond the fetched history
            continue
        try:
            diff_res = get_git_diff(ctx, base_commit=base, target_commit=target, path=path)
        except (ToolScopeError, GitRunnerError, OSError):
            continue
        diff_text = str(diff_res.get("safe_diff") or "").strip()
        if diff_res.get("status") != "success" or not diff_text:
            continue
        loc = f"diff:{target[:7]}:{mask_sensitive_text(path)}"
        _, ev_id = _record_code_evidence(
            db,
            project_id=project_id,
            baseline_commit=baseline_commit,
            locator=loc,
            excerpt=diff_text,
        )
        _link_event_code_evidence(
            db, project_id=project_id, event_ids=_path_targets(path), evidence_id=ev_id
        )
        out.confirmed_locators.append(loc)

    return out


def generate_decision_claims(
    db: Session,
    *,
    project_id: str,
    baseline_commit: str,
    run_id: str | None = None,
    decision_ids: list[str] | None = None,
    repo_root: Path | None = None,
    allowed_scope: list[str] | None = None,
    commit_range: int = DEFAULT_CROSSCHECK_COMMIT_RANGE,
) -> list[str]:
    """Create 1 Claim per DecisionRecord using ONLY events linked to that decision (TC-32)."""
    if decision_ids is not None:
        if not decision_ids:
            return []
        dec_rows = db.scalars(
            select(DecisionRecord).where(
                DecisionRecord.project_id == project_id,
                DecisionRecord.id.in_(decision_ids),
            )
        ).all()
        by_id = {d.id: d for d in dec_rows}
        decisions = [by_id[did] for did in decision_ids if did in by_id]
    else:
        decisions = list(
            db.scalars(select(DecisionRecord).where(DecisionRecord.project_id == project_id)).all()
        )
    if not decisions:
        return []

    created_ids: list[str] = []
    crosscheck_cache = RepoCrosscheckCache()
    for dec in decisions:
        dec_events = list(
            db.scalars(
                select(DevelopmentEvent)
                .join(
                    DecisionEvent,
                    (DecisionEvent.project_id == DevelopmentEvent.project_id)
                    & (DecisionEvent.event_id == DevelopmentEvent.id),
                )
                .where(
                    DecisionEvent.project_id == project_id,
                    DecisionEvent.decision_id == dec.id,
                )
            ).all()
        )
        # Deterministic order (statement text, semantics input): conversation order first.
        dec_events = order_events_by_log_seq(db, project_id=project_id, events=dec_events)
        facts = collect_event_link_facts(
            db, project_id=project_id, event_ids=[e.id for e in dec_events]
        )
        locators_by_event = facts.locators_by_event
        dec_locators: list[str] = [
            loc for ev in dec_events for loc in locators_by_event.get(ev.id, [])
        ]
        dec_groups = set(facts.source_groups)
        has_linked_code_evidence = facts.has_code_evidence

        confirmed_code_locs: list[str] = []
        range_note: str | None = None
        if repo_root is not None:
            cross = _crosscheck_decision_against_repo(
                db,
                project_id=project_id,
                repo_root=repo_root,
                baseline_commit=baseline_commit,
                allowed_scope=allowed_scope or [],
                dec_events=dec_events,
                commit_range=commit_range,
                cache=crosscheck_cache,
            )
            confirmed_code_locs = cross.confirmed_locators
            if cross.effective_range:
                # TC-56 (4): show the confirmation range on the claim.
                range_note = (
                    f"저장소 교차 확인 범위: 최근 {cross.effective_range}개 커밋(기준 커밋까지)."
                )
            dec_locators.extend(confirmed_code_locs)
            if confirmed_code_locs:
                dec_groups.add(SOURCE_GROUP_GIT_CODE)
        dec_has_code_source = has_linked_code_evidence or bool(confirmed_code_locs)

        extracted_for_sem = [
            ExtractedEvent(
                actor=ev.actor,  # type: ignore[arg-type]
                action=ev.action,  # type: ignore[arg-type]
                summary=ev.summary,
                evidence_locators=locators_by_event.get(ev.id) or ["unlinked"],
            )
            for ev in dec_events
        ]
        has_code_or_tool = compute_has_code_or_tool_evidence(
            dec_events,
            link_facts=facts,
            has_code_source=dec_has_code_source,
        )
        verification = verify_claim_semantics(
            events=extracted_for_sem,
            has_code_or_test_evidence=has_code_or_tool,
            source_groups=dec_groups,
            previous_decision_id=dec.previous_id,
        )
        actor_actions = ", ".join(dict.fromkeys(f"{ev.actor}:{ev.action}" for ev in dec_events))
        raw_stmt = (
            f"[결정] {dec.decision} ({actor_actions})"
            if actor_actions
            else f"[결정] {dec.decision}"
        )
        claim_id = uuid.uuid4().hex[:16]
        db.add(
            Claim(
                id=claim_id,
                project_id=project_id,
                statement=mask_sensitive_text(raw_stmt),
                verification_status=verification.verification_status,
                uncertainty_reason=verification.uncertainty_reason,
                decision_id=dec.id,
                created_run_id=run_id,
                claim_kind="decision",
            )
        )
        db.flush()
        linked_ev = resolve_verified_claim_evidence(
            db,
            project_id=project_id,
            baseline_commit=baseline_commit,
            verification_status=verification.verification_status,
            evidence_locators=dec_locators,
        )
        for ev_id in linked_ev:
            db.add(
                ClaimEvidence(
                    project_id=project_id,
                    claim_id=claim_id,
                    evidence_id=ev_id,
                    relation_status="supports",
                )
            )
        dec_claim = db.get(Claim, claim_id)
        if dec_claim is not None:
            reconcile_status_with_linked_groups(
                dec_claim,
                linked_groups=claim_source_groups(
                    db, project_id=project_id, evidence_ids=linked_ev
                ),
            )
            if range_note:
                dec_claim.uncertainty_reason = " ".join(
                    p for p in (dec_claim.uncertainty_reason, range_note) if p
                )
        created_ids.append(claim_id)
    return created_ids
