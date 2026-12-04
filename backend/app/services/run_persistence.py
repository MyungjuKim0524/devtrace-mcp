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
from app.domain.source_kinds import (
    CONVERSATION_LOG_KINDS,
    GIT_CODE_KINDS,
    SOURCE_KIND_GIT_CODE,
)
from app.security.masking import mask_sensitive_text
from app.services.evidence_verifier import (
    resolve_verified_claim_evidence,
    verify_evidence_references,
)
from app.tools.git_runner import GitRunnerError
from app.tools.git_tools import get_commit_history, get_git_diff, read_code
from app.tools.scope_guard import ToolScopeContext, ToolScopeError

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


def count_project_evidence_analysis(db: Session, project_id: str) -> dict[str, int]:
    """Return total, analyzed, and unanalyzed conversation-log Evidence counts (TC-26)."""
    total = (
        db.scalar(
            select(func.count())
            .select_from(Evidence)
            .join(
                Source,
                (Evidence.project_id == Source.project_id) & (Evidence.source_id == Source.id),
            )
            .where(
                Evidence.project_id == project_id,
                Source.kind.in_(CONVERSATION_LOG_KINDS),
            )
        )
        or 0
    )
    analyzed = (
        db.scalar(
            select(func.count())
            .select_from(Evidence)
            .join(
                Source,
                (Evidence.project_id == Source.project_id) & (Evidence.source_id == Source.id),
            )
            .where(
                Evidence.project_id == project_id,
                Source.kind.in_(CONVERSATION_LOG_KINDS),
                Evidence.analyzed_run_id.is_not(None),
            )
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


def compute_has_code_or_tool_evidence(
    events: Sequence[DevelopmentEvent],
    *,
    has_tool_by_event: dict[str, bool],
    has_code_source: bool,
) -> bool:
    """Return True if code source exists or every IMPLEMENT/VERIFY event has a tool call."""
    impl_verify = [e for e in events if e.action in {"IMPLEMENT", "VERIFY"}]
    if impl_verify:
        return all(has_tool_by_event.get(e.id, False) or has_code_source for e in impl_verify)
    return has_code_source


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
                    status=(
                        "DIRECT_OBSERVED" if target_ev.id in min_seq_by_event else "UNDETERMINED"
                    ),
                )
            )
        decision_ids.append(decision_id)
    return decision_ids


def persist_investigation_outcome(
    db: Session,
    *,
    project_id: str,
    baseline_commit: str,
    goal: str,
    result: InvestigationResult,
    repo_root: Path | None = None,
    allowed_scope: list[str] | None = None,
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
    decision_ids = rederive_project_decisions(db, project_id=project_id, goal=goal)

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

    decision_claim_ids = generate_decision_claims(
        db,
        project_id=project_id,
        baseline_commit=baseline_commit,
        run_id=result.run_id,
        decision_ids=decision_ids,
        repo_root=repo_root,
        allowed_scope=allowed_scope,
    )

    return {
        "event_count": len(event_ids),
        "events_with_verified_evidence": sum(verified_by_event),
        "decision_count": len(decision_ids),
        "decision_claim_count": len(decision_claim_ids),
        "claim_id": claim_id,
        "claim_evidence_count": len(linked_claim_evidence),
    }


_PATH_MENTION_RE = re.compile(r"[A-Za-z0-9_\-./]+\.[A-Za-z0-9]{1,5}")
_COMMIT_SHA_RE = re.compile(r"\b[0-9a-fA-F]{7,40}\b")


def _get_or_create_git_code_source(
    db: Session, *, project_id: str, baseline_commit: str
) -> Source:
    existing = db.scalar(
        select(Source)
        .where(
            Source.project_id == project_id,
            Source.kind == SOURCE_KIND_GIT_CODE,
            Source.version == baseline_commit,
        )
        .limit(1)
    )
    if existing is not None:
        return existing
    src = Source(
        id=f"src-{uuid.uuid4().hex[:12]}",
        project_id=project_id,
        kind=SOURCE_KIND_GIT_CODE,
        external_id=f"repo:{project_id}",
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
) -> tuple[str, str]:
    existing = db.execute(
        select(Evidence.locator, Evidence.id)
        .where(Evidence.project_id == project_id, Evidence.locator == locator)
        .limit(1)
    ).first()
    if existing is not None:
        return str(existing[0]), str(existing[1])
    src = _get_or_create_git_code_source(
        db, project_id=project_id, baseline_commit=baseline_commit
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


def _crosscheck_decision_against_repo(
    db: Session,
    *,
    project_id: str,
    repo_root: Path,
    baseline_commit: str,
    allowed_scope: list[str],
    dec_events: Sequence[DevelopmentEvent],
    max_tool_calls: int = 4,
) -> list[str]:
    """Deterministically verify IMPLEMENT/VERIFY events against a linked repo (TC-33)."""
    impl_verify = [e for e in dec_events if e.action in {"IMPLEMENT", "VERIFY"}]
    if not impl_verify or not repo_root.is_dir() or baseline_commit == "0" * 40:
        return []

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
    cand_shas: list[str] = []
    ev_paths: dict[str, set[str]] = {}
    ev_shas: dict[str, set[str]] = {}
    for ev in impl_verify:
        # S1: Extract paths/SHAs only from server-verified quote & stored excerpts.
        blob = "\n".join([ev.quote_text or "", *excerpts_by_ev.get(ev.id, [])])
        paths_for_ev = ev_paths.setdefault(ev.id, set())
        shas_for_ev = ev_shas.setdefault(ev.id, set())
        for m in _PATH_MENTION_RE.findall(blob):
            norm = m.strip("./")
            if norm:
                paths_for_ev.add(norm)
                if norm not in cand_paths:
                    cand_paths.append(norm)
        for sha in _COMMIT_SHA_RE.findall(blob):
            low = sha.lower()
            shas_for_ev.add(low)
            if low not in cand_shas:
                cand_shas.append(low)

    ctx = ToolScopeContext(
        project_id=project_id,
        repo_root=repo_root,
        baseline_commit=baseline_commit,
        allowed_scope=allowed_scope,
    )
    confirmed_locators: list[str] = []
    calls_used = 0

    for path in cand_paths:
        if calls_used >= max_tool_calls:
            break
        calls_used += 1
        try:
            res = read_code(ctx, path=path, start_line=1, end_line=80)
        except (ToolScopeError, GitRunnerError, OSError):
            continue
        excerpt = str(res.get("safe_excerpt") or "").strip()
        if res.get("status") == "success" and excerpt:
            loc = str(res["locator"])
            _, ev_id = _record_code_evidence(
                db,
                project_id=project_id,
                baseline_commit=baseline_commit,
                locator=loc,
                excerpt=excerpt,
            )
            mentioning_ids = [
                ev.id for ev in impl_verify if path in ev_paths.get(ev.id, set())
            ]
            _link_event_code_evidence(
                db, project_id=project_id, event_ids=mentioning_ids, evidence_id=ev_id
            )
            confirmed_locators.append(loc)

    if calls_used < max_tool_calls and (cand_shas or not confirmed_locators):
        calls_used += 1
        try:
            hist = get_commit_history(ctx, limit=5)
            commits = list(hist.get("commits") or [])
        except (ToolScopeError, GitRunnerError, OSError):
            commits = []
        target_idx: int | None = None
        if cand_shas:
            for idx, c in enumerate(commits):
                c_sha = str(c.get("commit_hash") or "").lower()
                if any(c_sha.startswith(s) for s in cand_shas):
                    target_idx = idx
                    break
        if target_idx is not None and target_idx + 1 < len(commits) and calls_used < max_tool_calls:
            calls_used += 1
            to_sha = str(commits[target_idx]["commit_hash"])
            from_sha = str(commits[target_idx + 1]["commit_hash"])
            try:
                diff_res = get_git_diff(ctx, from_commit=from_sha, to_commit=to_sha)
            except (ToolScopeError, GitRunnerError, OSError):
                diff_res = {}
            diff_text = str(diff_res.get("diff") or "").strip()
            if diff_res.get("status") == "success" and diff_text:
                loc = f"diff:{to_sha[:7]}"
                _, ev_id = _record_code_evidence(
                    db,
                    project_id=project_id,
                    baseline_commit=baseline_commit,
                    locator=loc,
                    excerpt=diff_text,
                )
                to_low = to_sha.lower()
                mentioning_ids = [
                    ev.id
                    for ev in impl_verify
                    if any(to_low.startswith(s) for s in ev_shas.get(ev.id, set()))
                ]
                _link_event_code_evidence(
                    db, project_id=project_id, event_ids=mentioning_ids, evidence_id=ev_id
                )
                confirmed_locators.append(loc)

    return confirmed_locators


def generate_decision_claims(
    db: Session,
    *,
    project_id: str,
    baseline_commit: str,
    run_id: str | None = None,
    decision_ids: list[str] | None = None,
    repo_root: Path | None = None,
    allowed_scope: list[str] | None = None,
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
            db.scalars(
                select(DecisionRecord).where(DecisionRecord.project_id == project_id)
            ).all()
        )
    if not decisions:
        return []

    created_ids: list[str] = []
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
                .order_by(DevelopmentEvent.id.asc())
            ).all()
        )
        ev_links = (
            db.execute(
                select(
                    EventEvidence.event_id,
                    Evidence.locator,
                    Evidence.tool_names_json,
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
                .where(
                    EventEvidence.project_id == project_id,
                    EventEvidence.event_id.in_([e.id for e in dec_events]),
                )
            ).all()
            if dec_events
            else []
        )

        locators_by_event: dict[str, list[str]] = {}
        has_tool_by_event: dict[str, bool] = {}
        dec_locators: list[str] = []
        has_linked_code_evidence = False
        for eid, loc, tools, src_kind in ev_links:
            locators_by_event.setdefault(eid, []).append(loc)
            dec_locators.append(loc)
            if tools:
                has_tool_by_event[eid] = True
            if src_kind in GIT_CODE_KINDS:
                has_linked_code_evidence = True

        confirmed_code_locs: list[str] = []
        if repo_root is not None:
            confirmed_code_locs = _crosscheck_decision_against_repo(
                db,
                project_id=project_id,
                repo_root=repo_root,
                baseline_commit=baseline_commit,
                allowed_scope=allowed_scope or [],
                dec_events=dec_events,
            )
            dec_locators.extend(confirmed_code_locs)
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
            has_tool_by_event=has_tool_by_event,
            has_code_source=dec_has_code_source,
        )
        verification = verify_claim_semantics(
            events=extracted_for_sem,
            has_code_or_test_evidence=has_code_or_tool,
            previous_decision_id=dec.previous_id,
        )
        actor_actions = ", ".join(
            dict.fromkeys(f"{ev.actor}:{ev.action}" for ev in dec_events)
        )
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
        created_ids.append(claim_id)
    return created_ids
