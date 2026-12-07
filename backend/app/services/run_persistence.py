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
from app.tools.git_tools import (
    get_commit_history,
    get_commit_parents,
    get_git_diff,
    get_repository_tree,
)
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


def derive_decisions(
    events: list[ExtractedEvent],
    *,
    goal: str,
    event_ids: Sequence[str] | None = None,
    target_decision_event_ids: Sequence[str | None] | None = None,
    unlinked_events_out: dict[int, tuple[str, str]] | None = None,
) -> list[_DecisionDraft]:
    """Deterministically group extracted events into decision drafts (ADR-018 B(a), PR2 2.1).

    DECIDE opens a decision; REVISE opens one that supersedes the targeted (or sole prior)
    decision. Context since the previous decision supplies problem / alternatives / constraints;
    APPROVE / REJECT / IMPLEMENT / VERIFY attach to their explicit target decision when given,
    to the sole prior decision when unambiguous, or remain unlinked when >= 2 decisions exist
    without an explicit target.
    """
    drafts: list[_DecisionDraft] = []
    pending: list[int] = []  # context event indexes since the last decision
    decision_index_by_event_id: dict[str, int] = {}

    for idx, ev in enumerate(events):
        ev_id = event_ids[idx] if event_ids is not None else None
        explicit_target = (
            target_decision_event_ids[idx] if target_decision_event_ids is not None else None
        )
        if ev.action in {"DECIDE", "REVISE"}:
            ctx = [events[i] for i in pending]
            problem = next((e.summary for e in ctx if e.action in _CONTEXT_PROBLEM), None)
            prev_index: int | None = None
            if ev.action == "REVISE":
                if explicit_target:
                    resolved = decision_index_by_event_id.get(explicit_target)
                    if resolved is not None and resolved < len(drafts):
                        prev_index = resolved
                    elif unlinked_events_out is not None:
                        unlinked_events_out[idx] = (
                            "INVALID_TARGET_UNLINKED",
                            "지정한 수정 대상 결정 사건을 찾을 수 없거나 순서가 올바르지 않아 "
                            "연결하지 못했습니다.",
                        )
                elif len(drafts) == 1:
                    prev_index = 0
                elif len(drafts) >= 2 and unlinked_events_out is not None:
                    unlinked_events_out[idx] = (
                        "AMBIGUOUS_UNLINKED",
                        "여러 결정이 존재하지만 수정 대상 결정 참조가 없어 이전 결정을 "
                        "확정할 수 없습니다.",
                    )

            draft = _DecisionDraft(
                problem=problem or f"조사 목표: {goal}",
                decision=ev.summary,
                state="REVISED" if ev.action == "REVISE" else "DECIDED",
                alternatives=[e.summary for e in ctx if e.action in _CONTEXT_ALTERNATIVE],
                constraints=[e.summary for e in ctx if e.action in _CONTEXT_CONSTRAINT],
                previous_index=prev_index,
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
            if ev_id:
                decision_index_by_event_id[ev_id] = len(drafts) - 1
            pending = []
        elif ev.action in _FOLLOWUP_RELATION:
            if explicit_target:
                resolved = decision_index_by_event_id.get(explicit_target)
                if resolved is not None and resolved < len(drafts):
                    drafts[resolved].links.append((idx, _FOLLOWUP_RELATION[ev.action]))
                elif unlinked_events_out is not None:
                    unlinked_events_out[idx] = (
                        "INVALID_TARGET_UNLINKED",
                        "지정한 대상 결정 사건이 같은 프로젝트의 선행 결정이 아니어서 "
                        "연결하지 못했습니다.",
                    )
            elif len(drafts) == 1:
                drafts[0].links.append((idx, _FOLLOWUP_RELATION[ev.action]))
            elif len(drafts) >= 2:
                if unlinked_events_out is not None:
                    unlinked_events_out[idx] = (
                        "AMBIGUOUS_UNLINKED",
                        "여러 결정이 존재하지만 대상 결정 참조가 없어 주제 연결을 "
                        "확정할 수 없습니다.",
                    )
            else:
                pending.append(idx)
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
    """Keep a stored claim consistent with its linked evidence (TC-49, PR1).

    `verify_claim` downgrades CORROBORATED when linked evidence spans < 2 source groups, and
    downgrades DIRECT_OBSERVED/CORROBORATED when no linked evidence exists, so the server
    never stores a status that its own tool would reject.
    """
    if claim.verification_status in {"CORROBORATED", "DIRECT_OBSERVED"} and not linked_groups:
        claim.verification_status = "UNDETERMINED"
        claim.uncertainty_reason = "연결된 검증 근거가 없어 판단 불가로 하향했습니다."
        return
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
        select(DevelopmentEvent)
        .where(DevelopmentEvent.project_id == project_id)
        .order_by(DevelopmentEvent.window_id, DevelopmentEvent.batch_index)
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

    unlinked_by_idx: dict[int, tuple[str, str]] = {}
    decision_ids: list[str] = []
    drafts = derive_decisions(
        derive_input,
        goal=goal,
        event_ids=[ev.id for ev in ordered_dev_events],
        target_decision_event_ids=[ev.target_decision_event_id for ev in ordered_dev_events],
        unlinked_events_out=unlinked_by_idx,
    )
    for idx, ev in enumerate(ordered_dev_events):
        if idx in unlinked_by_idx:
            ev.target_link_status, ev.unlinked_reason = unlinked_by_idx[idx]
        elif ev.action in _FOLLOWUP_RELATION or ev.action == "REVISE":
            if ev.target_decision_event_id:
                ev.target_link_status = "EXPLICIT"
                ev.unlinked_reason = None
            elif len(drafts) >= 1:
                ev.target_link_status = "IMPLICIT_LEGACY"
                ev.unlinked_reason = None
            else:
                ev.target_link_status = None
                ev.unlinked_reason = None

    followup_relations = set(_FOLLOWUP_RELATION.values())
    for draft in drafts:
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
            has_log_evidence = target_ev.id in min_seq_by_event
            if relation in followup_relations and not target_ev.target_decision_event_id:
                link_status = "UNDETERMINED"
            else:
                link_status = "DIRECT_OBSERVED" if has_log_evidence else "UNDETERMINED"
            db.add(
                DecisionEvent(
                    project_id=project_id,
                    decision_id=decision_id,
                    event_id=target_ev.id,
                    relation_type=relation,
                    status=link_status,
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
_CODE_EVIDENCE_EXCERPT_MAX_CHARS = 400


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
    truncated_dirs: set[str] = field(default_factory=set)
    recent_commits: list[dict[str, str]] | None = None
    history_failed: bool = False


@dataclass
class _CrosscheckResult:
    confirmed_locators: list[str] = field(default_factory=list)
    observed_diff_locators: list[str] = field(default_factory=list)
    unrelated_diff_locators: list[str] = field(default_factory=list)
    tool_calls: int = 0
    effective_range: int = 0
    inspected_commit_count: int = 0
    history_status: str = "NO_CHANGE_OBSERVED"
    limit_reason: str | None = None
    interpretation_notes: list[str] = field(default_factory=list)


_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_가-힣]{2,}")
_STOPWORDS = frozenset(
    {
        "implement",
        "implemented",
        "implementation",
        "add",
        "added",
        "update",
        "updated",
        "fix",
        "fixed",
        "change",
        "changed",
        "create",
        "created",
        "edit",
        "edited",
        "write",
        "written",
        "build",
        "built",
        "make",
        "made",
        "setup",
        "now",
        "here",
        "then",
        "also",
        "just",
        "only",
        "file",
        "files",
        "code",
        "test",
        "tests",
        "verify",
        "verified",
        "use",
        "using",
        "with",
        "for",
        "the",
        "and",
        "from",
        "into",
        "in",
        "on",
        "to",
        "of",
        "구현",
        "추가",
        "수정",
        "변경",
        "작성",
        "적용",
        "파일",
        "코드",
        "테스트",
        "검증",
        "확인",
        "사용",
        "기반",
        "도입",
        "결정",
        "완료",
    }
)
_TEST_RUNNER_RE = re.compile(
    r"\b(?:pytest|vitest|jest|unittest|go\s+test|cargo\s+test|npm\s+test)\b",
    re.IGNORECASE,
)
_TEST_COUNT_LINE_RE = re.compile(r"^\d+\s+(?:passed|failed|errors?|skipped|xfailed)\b")
_TEST_FAIL_RE = re.compile(r"\b[1-9]\d*\s+failed\b")
_TEST_PASS_RE = re.compile(r"\b[1-9]\d*\s+passed\b")
# Vitest / Jest per-test summary line ("Test Files ..." counts files and is not used).
_JS_TESTS_SUMMARY_RE = re.compile(r"^Tests:?\s+(\d+\s+(?:passed|failed)\b.*)$")


def _extract_diff_hunk_range(diff_text: str) -> str:
    """Summarize changed target-file line ranges from unified diff hunk headers."""
    ranges: list[str] = []
    for start_str, count_str in _HUNK_HEADER_RE.findall(diff_text)[:3]:
        start = int(start_str)
        count = int(count_str) if count_str else 1
        end = start + max(0, count - 1)
        ranges.append(f"L{start}-L{end}" if end > start else f"L{start}")
    return ",".join(ranges) if ranges else "L0"


def _is_comment_only_diff(diff_text: str, *, path: str = "") -> bool:
    """True when every added/removed line in `diff_text` is blank or a comment."""
    is_doc = path.lower().endswith((".md", ".rst", ".txt"))
    for line in diff_text.splitlines():
        if line.startswith(("+++ ", "--- ", "@@ ", "diff ", "index ")):
            continue
        if not line.startswith(("+", "-")):
            continue
        body = line[1:].strip()
        if not body:
            continue
        if not (
            (not is_doc and body.startswith("#"))
            or body.startswith("//")
            or body.startswith("/*")
            or body.startswith("*")
            or body.startswith('"""')
            or body.startswith("'''")
        ):
            return False
    return True


def _content_tokens_for_diff(
    *, path: str, events: Sequence[DevelopmentEvent], decision_text: str
) -> set[str]:
    path_parts = {p.lower() for p in re.split(r"[/._-]+", path) if p}
    texts = [
        decision_text,
        *(ev.summary or "" for ev in events),
        *(ev.quote_text or "" for ev in events),
    ]
    tokens: set[str] = set()
    for text in texts:
        for raw in _TOKEN_RE.findall(text):
            low = raw.lower()
            if low in _STOPWORDS or low in path_parts or low.isdigit():
                continue
            tokens.add(low)
            for sub in re.split(r"[_-]+", _CAMEL_SPLIT_RE.sub(" ", raw)):
                sub_low = sub.lower()
                if len(sub_low) >= 2 and sub_low not in _STOPWORDS and sub_low not in path_parts:
                    tokens.add(sub_low)
    return tokens


def _is_diff_relevant_to_events(
    diff_text: str,
    *,
    path: str,
    events: Sequence[DevelopmentEvent],
    decision_text: str,
) -> bool:
    """Separate mere file-change observation from claim-supporting diff (PR2 2.2)."""
    if _is_comment_only_diff(diff_text, path=path):
        return False
    tokens = _content_tokens_for_diff(path=path, events=events, decision_text=decision_text)
    additions = "\n".join(
        line[1:]
        for line in diff_text.splitlines()
        if line.startswith("+")
        and not line.startswith("+++ ")
        and not line[1:].lstrip().startswith(("#", "//", "/*", "*"))
    )
    added_tokens = {
        part.lower()
        for token in _TOKEN_RE.findall(additions)
        for part in (token, *_TOKEN_RE.findall(_CAMEL_SPLIT_RE.sub(" ", token).replace("_", " ")))
    }
    return bool(tokens & added_tokens)


_TEST_COUNT_RE = re.compile(r"(\d+)\s+(passed|failed|errors?)\b", re.IGNORECASE)


def _test_count(result: str) -> int | None:
    """Tests run in one record (passed + failed + errors), or None when no count is shown."""
    counts = [int(m.group(1)) for m in _TEST_COUNT_RE.finditer(result)]
    return sum(counts) if counts else None


def _classify_test_verification(
    db: Session,
    *,
    project_id: str,
    verify_events: Sequence[DevelopmentEvent],
) -> tuple[str, list[str], str]:
    """Classify test execution & pass/fail strictly from test result records (PR2 2.2).

    A bare tool call (`[도구 호출: Bash]`), SHA mention, or test-file diff never confirms
    test execution or pass. Returns (outcome, evidence_ids, reason) where outcome is one of
    'PASSED', 'FAILED', 'CONFLICT', or 'UNVERIFIED'.
    """
    if not verify_events:
        return "UNVERIFIED", [], "테스트 실행 및 결과 레코드가 확인되지 않아 보류 상태입니다."
    ev_ids = [ev.id for ev in verify_events]
    rows = db.execute(
        select(
            EventEvidence.event_id,
            Evidence.id,
            Evidence.speaker_role,
            Evidence.safe_excerpt,
            Source.kind,
            Evidence.seq,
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
        .where(
            EventEvidence.project_id == project_id,
            EventEvidence.event_id.in_(ev_ids),
        )
    ).all()

    passed_ids: list[str] = []
    failed_ids: list[str] = []
    # (log position, evidence id, outcome, tests counted or None) per result record (ADR-031 ②)
    records: list[tuple[int, str, str, int | None]] = []
    for _, eid, speaker_role, excerpt, kind, seq in rows:
        if kind not in CONVERSATION_LOG_KINDS or speaker_role != "tool":
            continue
        text = (excerpt or "").strip()
        if not text or text.startswith("[도구 호출:"):
            continue
        result_lines: list[str] = []
        # pytest prints "FAILED path::test - Error" lines before the "1 failed, 6 passed" count
        # line; keep reading so the count is not lost (ADR-031 ②).
        saw_failed_line = False
        for line in text.splitlines():
            line = line.strip(" =")
            prefix, sep, result = line.partition(":")
            if sep and _TEST_RUNNER_RE.match(prefix):
                line = result.strip()
            js_summary = _JS_TESTS_SUMMARY_RE.match(line)
            if _TEST_COUNT_LINE_RE.match(line):
                result_lines.append(line)
            elif js_summary:
                # Vitest "Tests  1 failed | 6 passed (7)", Jest "Tests: 1 failed, 6 passed, 7 total"
                result_lines.append(js_summary.group(1))
            elif line.startswith(("FAILED ", "FAIL ")):
                saw_failed_line = True
            elif line.startswith("PASS "):
                result_lines.append("1 passed")
        result = "\n".join(result_lines)
        total = _test_count(result)
        if saw_failed_line or _TEST_FAIL_RE.search(result):
            failed_ids.append(eid)
            records.append((int(seq or 0), eid, "FAILED", total))
        elif _TEST_PASS_RE.search(result):
            passed_ids.append(eid)
            records.append((int(seq or 0), eid, "PASSED", total))

    if passed_ids and failed_ids:
        # ADR-031 ②: a failure followed by a full re-run that passes is history, not a
        # contradiction. The latest record decides when it covers at least as many tests as
        # every earlier opposite record; a narrower re-run or unknown counts stays CONFLICT.
        latest = max(records, key=lambda r: (r[0], r[1]))
        opposite = [r for r in records if r[2] != latest[2]]
        latest_total = latest[3]
        opposite_totals = [r[3] for r in opposite]
        if (
            latest_total is not None
            and opposite_totals
            and all(t is not None for t in opposite_totals)
            and latest_total >= max(t for t in opposite_totals if t is not None)
        ):
            final, earlier = ("통과", "실패") if latest[2] == "PASSED" else ("실패", "통과")
            return (
                latest[2],
                [latest[1]],
                (
                    f"로그상 마지막 테스트 결과({latest_total}개)는 {final}입니다. "
                    f"그 전에 {earlier} 결과 {len(opposite)}건이 관측되었습니다"
                    "(마지막 실행이 이전 실행 이상의 테스트를 포함)."
                ),
            )
        all_ids = list(dict.fromkeys([*passed_ids, *failed_ids]))
        return (
            "CONFLICT",
            all_ids,
            (
                "통과한 테스트 결과와 실패한 테스트 결과가 함께 관측되어 상충합니다"
                "(마지막 실행의 테스트 수가 이전 실행보다 적거나 확인되지 않아 "
                "순서로 판정하지 않음)."
            ),
        )
    if failed_ids:
        return (
            "FAILED",
            list(dict.fromkeys(failed_ids)),
            "테스트 실행 결과에서 실패(FAILED)가 관측되었습니다.",
        )
    if passed_ids:
        return (
            "PASSED",
            list(dict.fromkeys(passed_ids)),
            "테스트 실행 결과 레코드에서 통과(PASSED)가 확인되었습니다.",
        )
    return (
        "UNVERIFIED",
        [],
        "단순 명령 호출·SHA 언급 또는 대화 진술만 있어 테스트 실행·통과 결과를 확정할 수 없습니다.",
    )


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
    masked = mask_sensitive_text(excerpt)[:_CODE_EVIDENCE_EXCERPT_MAX_CHARS]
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
    decision_text: str = "",
    commit_range: int = DEFAULT_CROSSCHECK_COMMIT_RANGE,
    cache: RepoCrosscheckCache | None = None,
    max_tool_calls: int = 6,
) -> _CrosscheckResult:
    """Confirm IMPLEMENT/VERIFY events against a linked repo (TC-33, TC-56, PR2 2.2).

    - Candidate paths and SHAs are resolved within commits reachable from `baseline_commit`.
    - Each changed path is diffed against the touching commit's ACTUAL parent (empty tree for
      root commits, first parent for merge commits; missing parent objects are reported as
      HISTORY_UNAVAILABLE rather than NO_CHANGE_OBSERVED).
    - Evidence locators preserve baseline SHA, parent SHA, target SHA, path, and diff hunk range.
    - Mere SHA mentions, test-file-only diffs, and unrelated diffs on the same path are separated
      from claim-supporting implementation changes.
    """
    out = _CrosscheckResult()
    impl_verify = [e for e in dec_events if e.action in {"IMPLEMENT", "VERIFY"}]
    if not impl_verify or not repo_root.is_dir() or baseline_commit == "0" * 40:
        out.history_status = "REPO_UNAVAILABLE" if impl_verify else "NO_CHANGE_OBSERVED"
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
        .join(
            Source,
            (Evidence.project_id == Source.project_id) & (Evidence.source_id == Source.id),
        )
        .where(
            EventEvidence.project_id == project_id,
            EventEvidence.event_id.in_(impl_ids),
            Source.kind.in_(CONVERSATION_LOG_KINDS),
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
            out.history_status = "BUDGET_EXHAUSTED"
            out.limit_reason = (
                f"도구 호출 예산 상한({max_tool_calls}회)에 도달해 나머지 이력을 "
                "조회하지 못했습니다."
            )
            return False
        out.tool_calls += n
        return True

    # 1) Candidate paths must exist in the baseline tree.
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
                return out
            try:
                listing = get_repository_tree(
                    ctx, path=directory, depth=1 if not directory else 64, limit=200
                )
                cache.dir_files[directory] = [str(f) for f in listing.get("files", [])]  # type: ignore[union-attr]
                if listing.get("truncated"):
                    cache.truncated_dirs.add(directory)
            except (ToolScopeError, GitRunnerError, OSError):
                cache.dir_files[directory] = None
        if cand in set(cache.dir_files.get(directory) or []):
            existing_paths.append(cand)
            for ev in impl_verify:
                if cand in ev_cands[ev.id]:
                    ev_paths[ev.id].add(cand)
        elif cache.dir_files.get(directory) is None or directory in cache.truncated_dirs:
            out.history_status = "HISTORY_UNAVAILABLE"
            out.limit_reason = (
                "기준 트리 조회 실패 또는 목록 한도로 후보 경로를 확인하지 못했습니다."
            )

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

    # 2) Recent commits reachable from baseline_commit (cached).
    if cache.recent_commits is None and not cache.history_failed:
        if not _spend():
            return out
        try:
            hist = get_commit_history(ctx, limit=effective_range)
            cache.recent_commits = list(hist.get("commits") or [])  # type: ignore[arg-type]
        except (ToolScopeError, GitRunnerError, OSError):
            cache.history_failed = True
    if cache.history_failed:
        out.history_status = "HISTORY_UNAVAILABLE"
        out.limit_reason = "기준 커밋의 Git 이력을 조회할 수 없습니다."
        return out

    recent = list(cache.recent_commits or [])[:effective_range]
    out.effective_range = effective_range
    out.inspected_commit_count = len(recent)
    recent_shas = [str(c.get("commit") or "").lower() for c in recent]
    recent_set = set(recent_shas)
    if not recent_shas:
        out.history_status = "HISTORY_UNAVAILABLE"
        out.limit_reason = "기준 커밋에서 도달 가능한 커밋 이력이 없습니다."
        return out

    # 3) Resolve mentioned SHAs uniquely within reachable commits (candidate exploration only).
    #    SHA mention alone never confirms implementation or test pass (PR2 2.2).
    for ev in impl_verify:
        for short_sha in sorted(ev_shas[ev.id]):
            matches = [full for full in recent_shas if full.startswith(short_sha)]
            if len(matches) > 1:
                out.interpretation_notes.append(
                    f"언급된 SHA({short_sha})가 범위 내 여러 커밋과 일치해 모호합니다."
                )
            elif len(matches) == 0 and len(recent_shas) >= effective_range:
                if out.history_status == "NO_CHANGE_OBSERVED":
                    out.history_status = "RANGE_EXHAUSTED"
                    out.limit_reason = (
                        f"최근 {effective_range}개 커밋 범위에서 SHA({short_sha})를 "
                        "찾지 못했습니다."
                    )

    # 4) Paths: find commit in range touching path, resolve ACTUAL parent, read diff.
    impl_only_events = [e for e in impl_verify if e.action == "IMPLEMENT"]
    for path in existing_paths:
        if not _spend(3):
            return out
        try:
            path_hist = [
                str(c.get("commit") or "").lower()
                for c in (
                    get_commit_history(ctx, path=path, limit=effective_range).get("commits") or []
                )  # type: ignore[union-attr]
            ]
        except (ToolScopeError, GitRunnerError, OSError):
            out.tool_calls -= 2
            out.history_status = "HISTORY_UNAVAILABLE"
            out.limit_reason = (
                f"경로({mask_sensitive_text(path)})의 커밋 이력을 조회할 수 없습니다."
            )
            continue
        touching = [i for i, sha in enumerate(path_hist) if sha in recent_set]
        if not touching:
            out.tool_calls -= 2
            if len(recent_shas) >= effective_range and out.history_status == "NO_CHANGE_OBSERVED":
                out.history_status = "RANGE_EXHAUSTED"
                out.limit_reason = (
                    f"최근 {effective_range}개 커밋 범위에서 경로({mask_sensitive_text(path)}) "
                    "변경을 찾지 못했습니다."
                )
            continue

        target = path_hist[touching[0]]
        try:
            parent_info = get_commit_parents(ctx, commit_sha=target)
        except (ToolScopeError, GitRunnerError, OSError):
            out.tool_calls -= 1
            out.history_status = "HISTORY_UNAVAILABLE"
            out.limit_reason = f"커밋({target[:7]})의 부모 이력을 조회할 수 없습니다."
            continue

        if not parent_info.get("parent_available", False):
            out.tool_calls -= 1
            out.history_status = "HISTORY_UNAVAILABLE"
            out.limit_reason = (
                f"커밋({target[:7]})의 부모 객체가 저장소에 없어 diff를 확인할 수 없습니다"
                "(shallow clone 또는 이력 부족)."
            )
            continue

        parent_type = str(parent_info.get("parent_type") or "single")
        selected_parent = parent_info.get("selected_parent")
        if parent_type == "root":
            base = _EMPTY_TREE_SHA
            parent_label = "empty"
            out.interpretation_notes.append(
                f"루트 커밋({target[:7]})은 빈 트리 대비 diff를 사용했습니다."
            )
        elif parent_type == "merge":
            base = str(selected_parent)
            parent_label = base
            parent_count = len(list(parent_info.get("parents") or []))  # type: ignore[arg-type]
            out.interpretation_notes.append(
                f"병합 커밋({target[:7]}, 부모 {parent_count}개)은 첫 번째 부모({base[:7]}) "
                "기준 diff를 사용했습니다."
            )
        else:
            base = str(selected_parent)
            parent_label = base

        try:
            diff_res = get_git_diff(ctx, base_commit=base, target_commit=target, path=path)
        except (ToolScopeError, GitRunnerError, OSError):
            out.history_status = "HISTORY_UNAVAILABLE"
            out.limit_reason = f"커밋({target[:7]})의 diff를 읽을 수 없습니다."
            continue
        diff_text = str(diff_res.get("safe_diff") or "").strip()
        if diff_res.get("status") != "success" or not diff_text:
            continue

        # A confirmed change must be quotable from the evidence that the API actually stores.
        clipped = len(diff_text) > _CODE_EVIDENCE_EXCERPT_MAX_CHARS
        evidence_diff = diff_text
        if clipped:
            evidence_diff = diff_text[:_CODE_EVIDENCE_EXCERPT_MAX_CHARS].rpartition("\n")[0]
        hunk_range = _extract_diff_hunk_range(evidence_diff)
        loc = (
            f"diff:{baseline_commit}..{parent_label}..{target}:"
            f"{mask_sensitive_text(path)}#{hunk_range}"
        )
        if len(loc) > 500:
            out.history_status = "HISTORY_UNAVAILABLE"
            out.limit_reason = "Git 근거 식별자가 저장 한도를 초과했습니다."
            continue
        _, ev_id = _record_code_evidence(
            db,
            project_id=project_id,
            baseline_commit=baseline_commit,
            locator=loc,
            excerpt=evidence_diff,
        )

        impl_targets = [ev for ev in impl_only_events if path in ev_paths.get(ev.id, set())]
        if is_test_path(path) and not impl_targets:
            # Test file diff alone is observed only; never confirms test execution/pass.
            out.observed_diff_locators.append(loc)
            continue

        relevant = _is_diff_relevant_to_events(
            evidence_diff,
            path=path,
            events=impl_targets or impl_verify,
            decision_text=decision_text,
        )
        if relevant and impl_targets:
            _link_event_code_evidence(
                db,
                project_id=project_id,
                event_ids=[ev.id for ev in impl_targets],
                evidence_id=ev_id,
            )
            out.confirmed_locators.append(loc)
            if out.limit_reason is None:
                out.history_status = "COMPLETE"
        else:
            out.observed_diff_locators.append(loc)
            if clipped or diff_res.get("truncated"):
                out.history_status = "DIFF_TRUNCATED"
                out.limit_reason = "저장 가능한 diff 발췌 범위에서 구현 지지를 확인하지 못했습니다."
            else:
                out.unrelated_diff_locators.append(loc)

    return out


def _persist_single_claim(
    db: Session,
    *,
    project_id: str,
    baseline_commit: str,
    run_id: str | None,
    decision_id: str,
    claim_kind: str,
    statement: str,
    verification_status: str,
    uncertainty_reason: str | None,
    locators: Sequence[str],
    conflict_evidence_ids: Sequence[str] = (),
) -> str:
    """Persist one Claim and its verified ClaimEvidence links using shared server rules."""
    claim_id = uuid.uuid4().hex[:16]
    db.add(
        Claim(
            id=claim_id,
            project_id=project_id,
            statement=mask_sensitive_text(statement),
            verification_status=verification_status,
            uncertainty_reason=mask_sensitive_text(uncertainty_reason)
            if uncertainty_reason
            else None,
            decision_id=decision_id,
            created_run_id=run_id,
            claim_kind=claim_kind,
        )
    )
    db.flush()

    if conflict_evidence_ids:
        ref_check = verify_evidence_references(
            db,
            project_id=project_id,
            baseline_commit=baseline_commit,
            evidence_ids=list(dict.fromkeys(conflict_evidence_ids)),
        )
        for ev_id in ref_check.verified_evidence_ids:
            db.add(
                ClaimEvidence(
                    project_id=project_id,
                    claim_id=claim_id,
                    evidence_id=ev_id,
                    relation_status="contradicts",
                )
            )
    else:
        linked_ev = resolve_verified_claim_evidence(
            db,
            project_id=project_id,
            baseline_commit=baseline_commit,
            verification_status=verification_status,
            evidence_locators=list(locators),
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
        clm = db.get(Claim, claim_id)
        if clm is not None:
            reconcile_status_with_linked_groups(
                clm,
                linked_groups=claim_source_groups(
                    db, project_id=project_id, evidence_ids=linked_ev
                ),
            )
    return claim_id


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
    """Create decision / implementation / verification Claims per DecisionRecord."""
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
        dec_events = order_events_by_log_seq(db, project_id=project_id, events=dec_events)
        facts = collect_event_link_facts(
            db, project_id=project_id, event_ids=[e.id for e in dec_events]
        )
        locators_by_event = facts.locators_by_event

        decision_evs = [e for e in dec_events if e.action not in {"IMPLEMENT", "VERIFY"}]
        impl_evs = [e for e in dec_events if e.action == "IMPLEMENT"]
        verify_evs = [e for e in dec_events if e.action == "VERIFY"]

        # 1) Decision recorded claim (strictly from decision-forming events)
        dec_only_facts = collect_event_link_facts(
            db, project_id=project_id, event_ids=[e.id for e in decision_evs]
        )
        dec_only_locs = [loc for ev in decision_evs for loc in locators_by_event.get(ev.id, [])]
        dec_sem = verify_claim_semantics(
            events=[
                ExtractedEvent(
                    actor=ev.actor,  # type: ignore[arg-type]
                    action=ev.action,  # type: ignore[arg-type]
                    summary=ev.summary,
                    evidence_locators=locators_by_event.get(ev.id) or ["unlinked"],
                )
                for ev in decision_evs
            ],
            has_code_or_test_evidence=bool(dec_only_locs),
            source_groups=dec_only_facts.source_groups,
            previous_decision_id=dec.previous_id,
        )
        dec_actor_actions = ", ".join(
            dict.fromkeys(f"{ev.actor}:{ev.action}" for ev in decision_evs)
        )
        dec_stmt = (
            f"[결정] {dec.decision} ({dec_actor_actions})"
            if dec_actor_actions
            else f"[결정] {dec.decision}"
        )
        created_ids.append(
            _persist_single_claim(
                db,
                project_id=project_id,
                baseline_commit=baseline_commit,
                run_id=run_id,
                decision_id=dec.id,
                claim_kind="decision",
                statement=dec_stmt,
                verification_status=dec_sem.verification_status,
                uncertainty_reason=dec_sem.uncertainty_reason,
                locators=dec_only_locs,
            )
        )

        # 2) Implementation claim (strictly from IMPLEMENT events + supporting Git diffs)
        cross = _CrosscheckResult()
        if repo_root is not None and (impl_evs or verify_evs):
            cross = _crosscheck_decision_against_repo(
                db,
                project_id=project_id,
                repo_root=repo_root,
                baseline_commit=baseline_commit,
                allowed_scope=allowed_scope or [],
                dec_events=dec_events,
                decision_text=dec.decision,
                commit_range=commit_range,
                cache=crosscheck_cache,
            )
        elif impl_evs and baseline_commit and baseline_commit != "0" * 40:
            cross.history_status = "HISTORY_UNAVAILABLE"
            cross.limit_reason = "현재 실행에서 기준 커밋의 저장소를 조회할 수 없습니다."

        impl_facts = collect_event_link_facts(
            db, project_id=project_id, event_ids=[e.id for e in impl_evs]
        )
        impl_locs = [
            loc
            for ev in impl_evs
            for loc in locators_by_event.get(ev.id, [])
            if not loc.startswith(("diff:", "commit:", "code:"))
        ]
        # Only supporting diffs (not unrelated diffs, not SHA-only mentions) confirm implementation.
        supporting_diffs = list(dict.fromkeys(cross.confirmed_locators))
        impl_groups = set(impl_facts.source_groups)
        if supporting_diffs:
            impl_groups.add(SOURCE_GROUP_GIT_CODE)
        impl_all_locs = list(dict.fromkeys([*impl_locs, *supporting_diffs]))

        limit_parts: list[str] = []
        if cross.effective_range:
            limit_parts.append(
                f"저장소 교차 확인 범위: 최근 {cross.effective_range}개 커밋"
                f"(조회 커밋 {cross.inspected_commit_count}개, 기준 커밋까지)."
            )
        if cross.limit_reason:
            limit_parts.append(f"조회 한계({cross.history_status}): {cross.limit_reason}")
        if cross.interpretation_notes:
            limit_parts.extend(cross.interpretation_notes)
        limit_note = " ".join(limit_parts) if limit_parts else None

        if not impl_evs and not supporting_diffs:
            impl_status = "UNDETERMINED"
            impl_reason = "구현 사건 또는 관련 코드 변경이 관측되지 않아 보류 상태입니다."
        elif supporting_diffs:
            impl_sem = verify_claim_semantics(
                events=[
                    ExtractedEvent(
                        actor=ev.actor,  # type: ignore[arg-type]
                        action=ev.action,  # type: ignore[arg-type]
                        summary=ev.summary,
                        evidence_locators=locators_by_event.get(ev.id) or ["unlinked"],
                    )
                    for ev in impl_evs
                ],
                has_code_or_test_evidence=True,
                source_groups=impl_groups,
                previous_decision_id=dec.previous_id,
            )
            impl_status = impl_sem.verification_status
            impl_reason = impl_sem.uncertainty_reason
        elif cross.unrelated_diff_locators:
            impl_status = "UNDETERMINED"
            impl_reason = (
                "대상 경로의 diff는 관측되었으나 결정·구현 내용과 무관한 변경으로 분류되어 "
                "구현 지지로 확정하지 않았습니다."
            )
        else:
            impl_status = "UNDETERMINED"
            impl_reason = "구현 주장에 대한 관련 코드 diff 근거가 확인되지 않아 보류 상태입니다."

        if limit_note:
            impl_reason = " ".join(p for p in (impl_reason, limit_note) if p)
        impl_observation = "관련 코드 변경 관측" if supporting_diffs else "코드 변경 확인 보류"

        created_ids.append(
            _persist_single_claim(
                db,
                project_id=project_id,
                baseline_commit=baseline_commit,
                run_id=run_id,
                decision_id=dec.id,
                claim_kind="implementation",
                statement=f"[구현] {impl_observation} · {dec.decision}",
                verification_status=impl_status,
                uncertainty_reason=impl_reason,
                locators=impl_all_locs,
            )
        )

        # 3) Verification claim (strictly from test result records, never test-file diffs alone)
        test_outcome, test_ev_ids, test_reason = _classify_test_verification(
            db, project_id=project_id, verify_events=verify_evs
        )
        test_locs: list[str] = []
        if test_ev_ids:
            test_locs = list(
                db.scalars(
                    select(Evidence.locator).where(
                        Evidence.project_id == project_id,
                        Evidence.id.in_(test_ev_ids),
                    )
                ).all()
            )

        if test_outcome == "PASSED":
            ver_status = "DIRECT_OBSERVED"
            ver_stmt = f"[검증: 통과] {dec.decision}"
            ver_reason = test_reason
            conflict_ids: list[str] = []
        elif test_outcome == "FAILED":
            ver_status = "DIRECT_OBSERVED"
            ver_stmt = f"[검증: 실패] {dec.decision}"
            ver_reason = test_reason
            conflict_ids = []
        elif test_outcome == "CONFLICT":
            ver_status = "UNDETERMINED"
            ver_stmt = f"[검증: 상충] {dec.decision}"
            ver_reason = test_reason
            conflict_ids = test_ev_ids
        else:
            ver_status = "UNDETERMINED"
            ver_stmt = f"[검증: 보류] {dec.decision}"
            ver_reason = test_reason
            conflict_ids = []

        if limit_note and test_outcome in {"UNVERIFIED", "CONFLICT"}:
            ver_reason = " ".join(p for p in (ver_reason, limit_note) if p)

        created_ids.append(
            _persist_single_claim(
                db,
                project_id=project_id,
                baseline_commit=baseline_commit,
                run_id=run_id,
                decision_id=dec.id,
                claim_kind="verification",
                statement=ver_stmt,
                verification_status=ver_status,
                uncertainty_reason=ver_reason,
                locators=test_locs,
                conflict_evidence_ids=conflict_ids,
            )
        )
    return created_ids
