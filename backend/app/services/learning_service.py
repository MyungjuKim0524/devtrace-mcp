"""P3 Socratic learning session service: bounded context, rule+LLM evaluation, and trace."""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import REPO_ROOT, Settings
from app.db.models import (
    DecisionEvent,
    DecisionRecord,
    DevelopmentEvent,
    EventEvidence,
    Evidence,
    LearningAttempt,
    LearningQuestion,
    LearningSession,
    Project,
    Source,
)
from app.domain.capabilities import has_valid_repository, project_has_verified_log
from app.domain.consent import can_send_to_third_party_llm, resolve_project_consent
from app.domain.learning import (
    LearningAction,
    LearningState,
    LLMSocraticEvalCandidate,
    NextAction,
    SessionStatus,
    compute_next_action_and_state,
    compute_overall_session_state,
    filter_llm_candidate_by_grounding,
)
from app.interfaces.llm import LLMClient, LLMRequest
from app.interfaces.trace import TraceBudgetSnapshot, TraceEvent, TraceUsage
from app.security.masking import mask_sensitive_text
from app.services.event_ordering import order_events_by_log_seq
from app.services.llm_factory import (
    DailyQuotaExhaustedError,
    GeminiResponseError,
    LLMProjectContext,
    build_llm_client,
)
from app.services.llm_guard import (
    SensitiveDataBlockedError,
    apply_redaction_words,
    estimate_tokens,
    load_redaction_words,
)
from app.tools.git_tools import get_repository_tree
from app.tools.scope_guard import ToolScopeContext
from app.trace.jsonl_sink import JsonlTraceSink

_LEARNING_PROMPT_VERSION = "socratic_eval.v1"
_EXCERPT_MAX_CHARS = 300
_NO_ANSWER_MARKERS = frozenset(
    {"모름", "모르겠음", "잘 모름", "잘 모르겠습니다", "idk", "unknown", "pass", "-"}
)
_MAX_EVIDENCE_PER_ANSWER = 5
_MIN_EVIDENCE_TARGET = 2
_DEFAULT_HISTORY_LIMIT = 20
_MAX_HISTORY_LIMIT = 50


class LearningNotFoundError(LookupError):
    """Raised when project, session, or question does not exist in scope."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class InsufficientGroundingError(ValueError):
    """Raised when a project lacks both valid repository files and grounded events/evidence."""


class LearningValidationError(ValueError):
    """Raised on invalid learning session/answer input."""


class AnswerTooLargeError(ValueError):
    """Raised when user answer exceeds configured character limit."""


class BaselineMismatchError(RuntimeError):
    """Raised when project baseline_commit changed after session/question creation."""


class IdempotencyConflictError(RuntimeError):
    """Raised when the same idempotency_key is reused with different question or answer."""


class QuestionNotCurrentError(RuntimeError):
    """Raised when an answer targets a question other than the server-chosen current one."""


class SessionClosedError(RuntimeError):
    """Raised when submitting to a COMPLETED or BUDGET_STOP session."""


class LearningLLMFailureError(RuntimeError):
    """Raised when structured LLM evaluation fails; session remains immutable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _question_key(project_id: str, level: str, key: str) -> str:
    raw = f"{project_id}|{level}|{key}".encode()
    digest = hashlib.sha1(raw, usedforsecurity=False).hexdigest()[:12]
    return f"lq-{digest}"


def _mask_and_redact(text: str, settings: Settings) -> str:
    words = load_redaction_words(settings.redaction_file)
    redacted = apply_redaction_words(text, words)
    return mask_sensitive_text(redacted)


def _resolve_local_repo_root(project: Project, settings: Settings) -> Path | None:
    """Return local repo root ONLY if already on disk (zero clone)."""
    if project.source_type == "local_path":
        raw = Path(project.repository_ref)
        candidate = raw if raw.is_absolute() else (REPO_ROOT / raw).resolve()
        if candidate.is_dir():
            return candidate
    cloned = (settings.repos_dir / project.id).resolve()
    if cloned.is_dir():
        return cloned
    return None


# Trailing Korean particles. Expected points are matched as substrings of the learner's answer,
# so "A안으로" in grounded text never matched "A안을" in an answer; stripping the particle keeps
# the concept ("A안") and only makes matching more lenient, never stricter.
_KOREAN_PARTICLES: tuple[str, ...] = (
    "으로",
    "에서",
    "에게",
    "까지",
    "부터",
    "하고",
    "보다",
    "을",
    "를",
    "은",
    "는",
    "이",
    "가",
    "에",
    "의",
    "와",
    "과",
    "로",
    "도",
)


_NOUN_FINAL_UNLIKELY_PARTICLES: tuple[str, ...] = ("에서", "에게", "에", "를")


def _strip_korean_particle(token: str) -> str:
    for particle in _KOREAN_PARTICLES:
        if token.endswith(particle) and len(token) - len(particle) >= 2:
            return token[: -len(particle)]
    return token


# Interview feedback quotes these tokens back ("빠진 키워드: …"), so a keyword must be a
# concept, not a conjugated predicate, markup, a bare number or a filler word. Found on the demo
# seed after TC-65 widened L5 to five decisions: '확인하겠습니다', '2번(완료한',
# '커밋했습니다(`c071fbb', '##', '지금' (2026-12-07 review).
_KEYWORD_SPLIT_RE = re.compile(r"[\s/:,·()\[\]{}\"'`~!?#*<>|=;]+")
_PREDICATE_ENDINGS: tuple[str, ...] = (
    "니다", "니까", "했다", "한다", "하다", "된다", "됐다", "였다", "었다", "았다", "겠다",
    "해요", "어요", "아요", "세요", "했고", "하고요",
)
_ADNOMINAL_ENDINGS: tuple[str, ...] = ("하는", "되는", "한", "된", "할", "될")
_NUMERIC_TOKEN_RE = re.compile(r"\d+[가-힣]?")
_FILLER_WORDS = frozenset({
    "지금", "이제", "가지", "일이", "이번", "다음", "먼저", "다시", "모두", "현재", "해당",
    "그리고", "또한", "아래", "위의", "이후", "이전", "부분",
})


def _keyword_candidate(raw: str) -> str | None:
    token = raw.strip(".")
    if not token or token.endswith(_PREDICATE_ENDINGS):
        return None
    if _NUMERIC_TOKEN_RE.fullmatch(token) or not re.search(r"[A-Za-z가-힣]", token):
        return None
    for ending in _ADNOMINAL_ENDINGS:
        stem = token[: -len(ending)]
        if token.endswith(ending) and len(stem) >= 2 and re.fullmatch(r"[가-힣]+", token):
            token = stem
            break
    for particle in _NOUN_FINAL_UNLIKELY_PARTICLES:
        # TC-68 S1: a one-syllable noun plus 에/에서/에게/를 ("앱에") cannot be stripped safely
        # (the general rule keeps a stem of 2+ syllables so 차이·결과·속도 stay whole) and was
        # demanded literally. These particles almost never end a noun, so drop the token.
        if token.endswith(particle) and len(token) - len(particle) < 2:
            return None
    token = _strip_korean_particle(token)
    # TC-68 F6: check numbers again after the particle is gone ("40개와" -> "40개").
    if len(token) < 2 or token in _FILLER_WORDS or _NUMERIC_TOKEN_RE.fullmatch(token):
        return None
    return token


def _display_name(name: str) -> str:
    """Project name without the local import stamp (" · 빌더 분석 <time>", TC-68)."""
    return name.split(" · 빌더 분석")[0].strip() or name


def _extract_keywords(text: str, *, limit: int = 4) -> list[str]:
    """Deterministically extract short non-trivial concept tokens from grounded text."""
    stopwords = {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "using",
        "프로젝트",
        "구현",
        "결정",
        "사용",
        "관련",
        "기반",
        "처리",
        "확인",
        "위해",
        "반영",
        "적용",
        "진행",
        "수행",
        "제공",
        "변경",
        "수정",
        "추가",
        "생성",
        "작성",
        "유지",
        "포함",
        "설정",
        "선택",
        "추천",
        # TC-68: event summaries start with the actor and tool wording ("사용자가 …",
        # "AI가 편집 도구 호출로 …"); a learner explaining the work would not say these.
        "사용자",
        "ai",
        "도구",
        "호출",
        "편집",
    }
    tokens: list[str] = []
    for raw in _KEYWORD_SPLIT_RE.split(text):
        cleaned = _keyword_candidate(raw)
        if cleaned and cleaned.lower() not in stopwords and cleaned not in tokens:
            tokens.append(cleaned)
        if len(tokens) >= limit:
            break
    return tokens


def _emit_learning_trace(
    settings: Settings,
    *,
    project_id: str,
    session_id: str,
    step: str,
    result_status: str,
    safe_args: dict[str, Any],
    attempt: int = 1,
    latency_ms: int = 0,
    llm_calls_used: int = 0,
    llm_calls_limit: int = 5,
    tokens_used: int = 0,
    tokens_limit: int | None = None,
    evidence_refs: list[str] | None = None,
    error_code: str | None = None,
) -> None:
    sink = JsonlTraceSink(settings.log_dir)
    event = TraceEvent(
        trace_id=f"learn-{session_id}",
        span_id=str(uuid.uuid4())[:12],
        project_id=project_id,
        step=step,  # type: ignore[arg-type]
        tool_name="socratic_learning",
        prompt_version=_LEARNING_PROMPT_VERSION,
        safe_args=safe_args,
        result_status=result_status,  # type: ignore[arg-type]
        attempt=max(1, attempt),
        latency_ms=max(0, latency_ms),
        usage=TraceUsage(input_tokens=tokens_used, output_tokens=0) if tokens_used else None,
        budget=TraceBudgetSnapshot(
            tool_calls_used=llm_calls_used,
            tool_calls_limit=max(1, llm_calls_limit),
            tokens_used=tokens_used,
            tokens_limit=tokens_limit,
        ),
        evidence_refs=evidence_refs or [],
        error_code=error_code,
    )
    sink.emit(event)


_RATIONALE_RELATIONS = frozenset({"alternative", "constraint"})


def _distinct_alternative_count(dec: DecisionRecord) -> int:
    """Count non-empty alternatives that differ from the decision text itself."""
    decision_norm = " ".join(str(dec.decision or "").split()).casefold()
    seen: set[str] = set()
    for raw in dec.alternatives or []:
        alt_norm = " ".join(str(raw).split()).casefold()
        if alt_norm and alt_norm != decision_norm:
            seen.add(alt_norm)
    return len(seen)


def _rank_decisions_with_grounding(
    db: Session, *, project_id: str, limit: int = 20
) -> tuple[list[DecisionRecord], dict[str, dict[str, Any]]]:
    """Return decisions ordered for L5 questions plus the evidence linked to each decision.

    Decisions with linked evidence come first (a trade-off question needs something to grade
    against), then earliest log order (Evidence.seq > 0), with a deterministic id tie-break.
    Log order makes no claim about question quality; "more alternatives first" (D5 as first
    approved) was dropped on 2026-12-08 because on the demo seed the 3-alternative decisions were
    mis-extractions while the real trade-offs had one alternative (owner approval).
    """
    decisions = db.scalars(
        select(DecisionRecord)
        .where(DecisionRecord.project_id == project_id)
        .order_by(DecisionRecord.id.asc())
        .limit(limit)
    ).all()
    grounding: dict[str, dict[str, Any]] = {
        d.id: {"event_ids": [], "evidence_ids": [], "rationale_text": "", "min_seq": float("inf")}
        for d in decisions
    }
    if not decisions:
        return [], grounding
    rows = db.execute(
        select(
            DecisionEvent.decision_id,
            DecisionEvent.event_id,
            DecisionEvent.relation_type,
            Evidence.id,
            Evidence.safe_excerpt,
            Evidence.seq,
        )
        .join(
            EventEvidence,
            (EventEvidence.project_id == DecisionEvent.project_id)
            & (EventEvidence.event_id == DecisionEvent.event_id),
        )
        .join(
            Evidence,
            (Evidence.project_id == EventEvidence.project_id)
            & (Evidence.id == EventEvidence.evidence_id),
        )
        .where(
            DecisionEvent.project_id == project_id,
            DecisionEvent.decision_id.in_([d.id for d in decisions]),
        )
        .order_by(Evidence.seq.asc(), Evidence.id.asc())
    ).all()
    rationale: dict[str, list[tuple[str, str]]] = {d.id: [] for d in decisions}
    other: dict[str, list[str]] = {d.id: [] for d in decisions}
    for decision_id, event_id, relation, evidence_id, excerpt, seq in rows:
        g = grounding[decision_id]
        if event_id not in g["event_ids"]:
            g["event_ids"].append(event_id)
        if seq is not None and int(seq) > 0:
            g["min_seq"] = min(g["min_seq"], int(seq))
        if relation in _RATIONALE_RELATIONS:
            rationale[decision_id].append((evidence_id, excerpt or ""))
        else:
            other[decision_id].append(evidence_id)
    for d in decisions:
        g = grounding[d.id]
        ordered = [eid for eid, _ in rationale[d.id]] + other[d.id]
        g["evidence_ids"] = list(dict.fromkeys(ordered))
        g["rationale_text"] = " ".join(text for _, text in rationale[d.id][:2])
    ranked = sorted(
        decisions,
        key=lambda d: (
            0 if grounding[d.id]["evidence_ids"] else 1,
            grounding[d.id]["min_seq"],
            d.id,
        ),
    )
    return ranked, grounding


def _build_question_candidates(
    db: Session,
    settings: Settings,
    project: Project,
    *,
    target_level: str | None,
) -> list[dict[str, Any]]:
    """Build deterministic L1-L5 question specs from existing DB/disk state (zero clone/LLM)."""
    # TC-68 F1: read all events (bounded) and order by log position before choosing; reading an
    # unordered first 30 dropped the earliest request once a project had more than 30 events.
    events = db.scalars(
        select(DevelopmentEvent)
        .where(DevelopmentEvent.project_id == project.id)
        .limit(_MAX_EVENTS_FOR_QUESTIONS)
    ).all()
    all_ordered = order_events_by_log_seq(db, project_id=project.id, events=events)
    ordered_events = all_ordered[:10]

    def _first(actions: set[str]) -> DevelopmentEvent | None:
        return next((ev for ev in all_ordered if ev.action in actions), None)

    # F2: the overview question is about what the user set out to build -> first request.
    request_ev = _first({"REQUEST"})
    overview_ev = request_ev or (all_ordered[0] if all_ordered else None)
    # F4/F5: one event per stage of the recorded work, in log order.
    impl_ev = _first({"IMPLEMENT"})
    verify_ev = _first({"VERIFY"})
    stage_events = [
        ev for ev in (request_ev, _first({"DECIDE", "REVISE"}), impl_ev, verify_ev) if ev
    ]
    impl_pair = [ev for ev in (impl_ev, verify_ev) if ev]

    chosen = [*ordered_events, *stage_events, *([overview_ev] if overview_ev else [])]
    event_ids = list(dict.fromkeys(ev.id for ev in chosen))
    event_ev_map: dict[str, list[str]] = {}
    if event_ids:
        links = db.execute(
            select(EventEvidence.event_id, Evidence.id)
            .join(
                Evidence,
                (Evidence.project_id == EventEvidence.project_id)
                & (Evidence.id == EventEvidence.evidence_id),
            )
            .where(EventEvidence.project_id == project.id, EventEvidence.event_id.in_(event_ids))
            .order_by(Evidence.seq.asc(), Evidence.id.asc())
        ).all()
        for ev_id, eid in links:
            lst = event_ev_map.setdefault(ev_id, [])
            if len(lst) < _MAX_EVIDENCE_PER_ANSWER:
                lst.append(eid)

    evidences = db.scalars(
        select(Evidence)
        .where(Evidence.project_id == project.id)
        .order_by(Evidence.seq.asc(), Evidence.id.asc())
        .limit(20)
    ).all()
    ev_by_id = {ev.id: ev for ev in evidences}
    default_eids = [ev.id for ev in evidences[:_MAX_EVIDENCE_PER_ANSWER]]

    decisions, decision_grounding = _rank_decisions_with_grounding(db, project_id=project.id)

    local_files: list[str] = []
    repo_root = _resolve_local_repo_root(project, settings)
    if repo_root is not None and has_valid_repository(project):
        try:
            ctx = ToolScopeContext(
                project_id=project.id,
                repo_root=repo_root,
                baseline_commit=project.baseline_commit,
                allowed_scope=project.allowed_scope or ["."],
            )
            res = get_repository_tree(ctx, limit=20)
            if isinstance(res, dict):
                local_files = [str(p) for p in res.get("files", [])[:20]]
        except Exception:
            local_files = []

    candidates: list[dict[str, Any]] = []

    # L1: Service purpose / overview
    if overview_ev or local_files or evidences:
        ev_sample = overview_ev
        eids = (event_ev_map.get(ev_sample.id, []) if ev_sample else []) or default_eids[:3]
        files = [ev_by_id[eid].locator for eid in eids if eid in ev_by_id] or local_files[:3]
        # Expected points come from readable grounded text (event summary, evidence excerpts,
        # repo paths), never from evidence locators such as "log:<session>#<uuid>" that a
        # learner cannot know and that would make EXPLAINABLE unreachable.
        expected = _extract_keywords(
            (ev_sample.summary if ev_sample else "")
            + " "
            + " ".join((ev_by_id[eid].safe_excerpt or "") for eid in eids[:2] if eid in ev_by_id)
            + " "
            + " ".join(local_files[:2]),
            limit=3,
        ) or ["서비스"]
        candidates.append(
            {
                "question_key": _question_key(project.id, "L1", "service_overview"),
                "level": "L1",
                "scope": "service",
                "question_text": (
                    f"[{_display_name(project.name)}] 이 프로젝트가 해결하려는 핵심 문제와 "
                    "주요 기능은 무엇인가요?"
                ),
                "grounding_snapshot": {
                    "evidence_ids": eids[:_MAX_EVIDENCE_PER_ANSWER],
                    "event_ids": [ev_sample.id] if ev_sample else [],
                    "decision_id": None,
                    "files": [mask_sensitive_text(f) for f in files[:5]],
                    "expected_points": [mask_sensitive_text(p) for p in expected],
                    "answer_grounding": "evidence",
                },
            }
        )

    # L2: Architecture / components — only with a repository tree. TC-68 F3: from conversation
    # excerpts alone the question had no answer in the record (it quoted the L1 request).
    if local_files:
        files = local_files[:5] or [e.locator for e in evidences[:5]]
        if local_files:
            expected = _extract_keywords(" ".join(local_files[:3]), limit=3) or ["아키텍처"]
            component_hint = f"({', '.join(mask_sensitive_text(f) for f in local_files[:3])})"
        else:
            # No repo tree on disk: ground on evidence text, not on locator strings.
            expected = _extract_keywords(
                " ".join((e.safe_excerpt or "") for e in evidences[:3]), limit=3
            ) or ["아키텍처"]
            component_hint = ""
        candidates.append(
            {
                "question_key": _question_key(project.id, "L2", "architecture_components"),
                "level": "L2",
                "scope": "architecture",
                "question_text": (
                    f"프로젝트의 주요 컴포넌트{component_hint}는 어떤 역할을 담당하고 "
                    "어떻게 연결되나요?"
                ),
                "grounding_snapshot": {
                    "evidence_ids": default_eids[:_MAX_EVIDENCE_PER_ANSWER],
                    "event_ids": [],
                    "decision_id": None,
                    "files": [mask_sensitive_text(f) for f in files[:5]],
                    "expected_points": [mask_sensitive_text(p) for p in expected],
                    "answer_grounding": "evidence",
                },
            }
        )

    # L3: Recorded work flow (TC-68 F4: the record holds request -> decision -> implementation
    # -> verification events, not a code data flow, so the question asks about that).
    if stage_events or ordered_events:
        flow_events = stage_events or ordered_events[:3]
        eids: list[str] = []
        for fev in flow_events:
            for eid in event_ev_map.get(fev.id, []):
                if eid not in eids and len(eids) < _MAX_EVIDENCE_PER_ANSWER:
                    eids.append(eid)
        if not eids:
            eids = default_eids[:3]
        # TC-68: one key point per stage so the flow question is graded on the flow itself
        # (the combined text yielded only request words).
        expected = []
        for fev in flow_events:
            for kw in _extract_keywords(fev.summary, limit=4):
                if kw not in expected:
                    expected.append(kw)
                    break
        expected = expected[:4] or _extract_keywords(
            " ".join(fev.summary for fev in flow_events), limit=4
        ) or ["흐름"]
        candidates.append(
            {
                "question_key": _question_key(project.id, "L3", "workflow_sequence"),
                "level": "L3",
                "scope": "workflow",
                "question_text": (
                    "기록된 작업은 어떤 순서로 진행됐나요? 요청에서 결정·구현·검증까지 단계별로 "
                    "설명해 보세요."
                ),
                "grounding_snapshot": {
                    "evidence_ids": eids[:_MAX_EVIDENCE_PER_ANSWER],
                    "event_ids": [fev.id for fev in flow_events],
                    "decision_id": None,
                    "files": [
                        mask_sensitive_text(ev_by_id[eid].locator)
                        for eid in eids
                        if eid in ev_by_id
                    ][:5],
                    "expected_points": [mask_sensitive_text(p) for p in expected],
                    "answer_grounding": "evidence",
                },
            }
        )

    # L4: Implementation. TC-68 F5: with recorded implementation/verification events ask about
    # those; the code-level wording is kept only for a repository without such events.
    if impl_pair or (local_files and evidences):
        target_ev = impl_pair[0] if impl_pair else None
        eids = []
        for iev in impl_pair:
            for eid in event_ev_map.get(iev.id, []):
                if eid not in eids and len(eids) < _MAX_EVIDENCE_PER_ANSWER:
                    eids.append(eid)
        eids = eids or default_eids[:3]
        summary_src = (
            " ".join(iev.summary for iev in impl_pair)
            if impl_pair
            else (evidences[0].safe_excerpt or "")
        )
        expected = _extract_keywords(summary_src, limit=3) or ["검증"]
        l4_text = (
            "기록된 핵심 구현은 무엇이었고, 어떻게 검증했나요? 테스트나 확인 결과를 포함해 "
            "설명해 보세요."
            if impl_pair
            else "핵심 구현과 예외·검증 처리는 코드에서 어떻게 동작하나요?"
        )
        candidates.append(
            {
                "question_key": _question_key(
                    project.id, "L4", target_ev.id if target_ev else "impl_core"
                ),
                "level": "L4",
                "scope": "implementation",
                "question_text": l4_text,
                "grounding_snapshot": {
                    "evidence_ids": eids[:_MAX_EVIDENCE_PER_ANSWER],
                    "event_ids": [iev.id for iev in impl_pair],
                    "decision_id": None,
                    "files": [
                        mask_sensitive_text(ev_by_id[eid].locator)
                        for eid in eids
                        if eid in ev_by_id
                    ][:5],
                    "expected_points": [mask_sensitive_text(p) for p in expected],
                    "answer_grounding": "evidence",
                },
            }
        )

    # L5: Decision tradeoff + bounded what_if (first 5 decisions in log order with a distinct
    # alternative, D5 revised 2026-12-08)
    # An alternative identical to the decision text is not an alternative (review follow-up).
    l5_decisions = [dec for dec in decisions if _distinct_alternative_count(dec) > 0][:5]
    for dec in l5_decisions:
        grounding = decision_grounding[dec.id]
        alts = [str(a).strip() for a in (dec.alternatives or []) if str(a).strip()]
        constraints = [str(c).strip() for c in (dec.constraints or []) if str(c).strip()]
        # The question asks *why* this decision was chosen, so expected points come from the
        # recorded reasons (excerpts of the alternative/constraint events, then the alternative
        # and constraint summaries) and the decision itself. The problem text is left out: it is
        # linked by extraction order and can belong to another request (O-31), which made a
        # correct, grounded reason grade as NEEDS_LEARNING.
        expected = _extract_keywords(
            " ".join(
                [
                    grounding["rationale_text"],
                    " ".join(alts),
                    " ".join(constraints),
                    dec.decision,
                ]
            ),
            limit=4,
        ) or ["결정"]
        alt_text = ", ".join(alts[:2]) if alts else "다른 선택지"
        candidates.append(
            {
                "question_key": _question_key(project.id, "L5", f"tradeoff:{dec.id}"),
                "level": "L5",
                "scope": "decision_tradeoff",
                # TC-68: the decision text often ends in "결정" itself and the alternative
                # slot can hold a comparison step rather than an option, so name both neutrally.
                "question_text": (
                    f"기록된 결정: '{mask_sensitive_text(dec.decision[:80])}'. 이 방향을 택한 "
                    "이유는 무엇일까요? 기록된 대안·비교 내용"
                    f"('{mask_sensitive_text(alt_text[:100])}')과 견주면 무엇을 얻고 무엇을 "
                    "포기했나요?"
                ),
                "grounding_snapshot": {
                    "evidence_ids": (grounding["evidence_ids"] or default_eids)[
                        :_MAX_EVIDENCE_PER_ANSWER
                    ],
                    "event_ids": grounding["event_ids"],
                    "decision_id": dec.id,
                    "files": [],
                    "expected_points": [mask_sensitive_text(p) for p in expected],
                    "answer_grounding": "evidence",
                },
            }
        )
        # Same rule as get_learning_question (TC-38): a what-if needs a recorded
        # constraint; an alternative is not a "condition" and made awkward questions.
        if dec.constraints:
            cond = dec.constraints[0]
            candidates.append(
                {
                    "question_key": _question_key(project.id, "L5", f"what_if:{dec.id}:0"),
                    "level": "L5",
                    "scope": "what_if",
                    "question_text": (
                        f"가정 변경: '{mask_sensitive_text(str(cond)[:100])}' 조건이 달라진다면 "
                        f"현재 '{mask_sensitive_text(dec.decision[:80])}' 설계에서 무엇을 "
                        "바꿔야 할까요?"
                    ),
                    "grounding_snapshot": {
                        "evidence_ids": (grounding["evidence_ids"] or default_eids)[:2],
                        "event_ids": grounding["event_ids"],
                        "decision_id": dec.id,
                        "files": [],
                        "expected_points": _extract_keywords(f"{cond} {dec.decision}", limit=2)
                        or ["대안"],
                        "answer_grounding": "none",
                    },
                }
            )

    if target_level:
        wanted = target_level.strip().upper()
        filtered = [c for c in candidates if c["level"] == wanted]
        if filtered:
            candidates = filtered

    return candidates[: settings.learning_max_questions]


def _compute_allowed_next_tools(session_status: str, *, has_repo: bool) -> list[str]:
    """Return server-owned allowlist of next tools for this learning session state."""
    # TC-68 S2: read-only record lookups the prompt uses to compare an answer with the
    # decision record; they cannot move the session or change a label.
    record_tools = ["get_evidence", "get_decision_trace", "search_evidence"]
    if session_status != SessionStatus.ACTIVE.value:
        return ["get_learning_session", "delete_learning_session", *record_tools]
    tools = [
        "answer_learning_question",
        "get_learning_session",
        "delete_learning_session",
        *record_tools,
    ]
    if has_repo:
        tools.append("read_repo_file")
    return tools


def create_learning_session_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    mode: str = "learning",
    goal: str = "",
    level: str | None = None,
    retention_hours: int | None = None,
) -> dict[str, Any]:
    """Create a Socratic learning session with zero clone and zero re-analysis.

    retention_hours caps how long the session is kept (the contest profile passes the
    private-project retention so learner answers never outlive the 72h policy).
    """
    cleanup_expired_learning_sessions(db)
    project = db.get(Project, project_id)
    if project is None:
        raise LearningNotFoundError("PROJECT_NOT_FOUND", "프로젝트를 찾을 수 없습니다.")

    if mode not in {"learning", "technical_defense"}:
        raise LearningValidationError("mode는 learning 또는 technical_defense여야 합니다.")
    if level is not None and level.strip().upper() not in {"L1", "L2", "L3", "L4", "L5"}:
        raise LearningValidationError("level은 L1~L5 중 하나여야 합니다.")

    question_specs = _build_question_candidates(db, settings, project, target_level=level)
    if not question_specs:
        has_repo = has_valid_repository(project)
        has_log = project_has_verified_log(db, project_id)
        if not has_repo and not has_log:
            raise InsufficientGroundingError(
                "학습 세션을 생성할 저장소 파일 또는 검증된 근거가 없습니다."
            )
        raise InsufficientGroundingError("학습 질문 생성에 필요한 최소 근거가 부족합니다.")

    now = datetime.now(UTC)
    budgets = {
        "max_questions": len(question_specs),
        "max_attempts_per_question": settings.learning_max_attempts_per_question,
        "max_llm_calls": settings.learning_max_llm_calls_per_session,
        "max_context_chars": settings.learning_context_max_chars,
        "max_context_tokens": settings.learning_context_max_tokens,
        "llm_calls_used": 0,
        "total_attempts": 0,
    }
    states: dict[str, Any] = {
        "overall": LearningState.UNASSESSED.value,
        "questions": {q["question_key"]: LearningState.UNASSESSED.value for q in question_specs},
    }

    session = LearningSession(
        project_id=project.id,
        baseline_commit=project.baseline_commit,
        mode=mode,
        goal=mask_sensitive_text(goal)[:500],
        current_level=question_specs[0]["level"],
        status=SessionStatus.ACTIVE.value,
        states_json=states,
        budgets_json=budgets,
        retention_expires_at=now
        + timedelta(
            hours=min(
                settings.learning_session_retention_hours,
                retention_hours or settings.learning_session_retention_hours,
            )
        ),
        created_at=now,
        updated_at=now,
    )
    db.add(session)
    db.flush()

    created_questions: list[LearningQuestion] = []
    for idx, spec in enumerate(question_specs):
        q = LearningQuestion(
            project_id=project.id,
            session_id=session.id,
            question_key=spec["question_key"],
            order_index=idx,
            level=spec["level"],
            scope=spec["scope"],
            prompt_version=_LEARNING_PROMPT_VERSION,
            question_text=spec["question_text"],
            baseline_commit=project.baseline_commit,
            grounding_snapshot_json=spec["grounding_snapshot"],
            status=LearningState.UNASSESSED.value,
            attempt_count=0,
            created_at=now,
        )
        db.add(q)
        created_questions.append(q)

    # Question ids come from the column default, applied at flush; without this flush
    # current_question_id was stored as None and the current-question binding never applied
    # to the first question.
    db.flush()
    first_q = created_questions[0]
    # Assign a new dict: re-assigning the same (mutated) dict to a JSON column after the
    # flush is not detected as a change, so these keys were never written.
    session.states_json = {
        **states,
        "current_question_id": first_q.id,
        "termination_reason": None,
    }
    db.commit()

    _emit_learning_trace(
        settings,
        project_id=project.id,
        session_id=session.id,
        step="goal_init",
        result_status="success",
        safe_args={
            "mode": mode,
            "question_count": len(created_questions),
            "baseline_commit": project.baseline_commit[:12],
        },
        llm_calls_used=0,
        llm_calls_limit=budgets["max_llm_calls"],
        tokens_limit=budgets["max_context_tokens"],
    )

    has_repo = has_valid_repository(project)
    return {
        "session_id": session.id,
        "project_id": project.id,
        "baseline_commit": session.baseline_commit,
        "mode": session.mode,
        "goal": session.goal,
        "status": session.status,
        "current_level": session.current_level,
        "states": session.states_json,
        "budgets": session.budgets_json,
        "termination_reason": None,
        "allowed_next_tools": _compute_allowed_next_tools(session.status, has_repo=has_repo),
        "question": _serialize_question(first_q),
        "questions": [_serialize_question(q) for q in created_questions],
    }


def _is_session_expired(session: LearningSession, now: datetime) -> bool:
    expires = session.retention_expires_at
    if expires is None:
        return False
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=UTC)
    return expires <= now


def _get_live_session(db: Session, *, project_id: str, session_id: str) -> LearningSession:
    """Load a session in project scope; an expired one is deleted and reported as not found.

    The retention sweep only runs at startup / session creation, so access must not serve a
    session past retention_expires_at in between.
    """
    session = db.scalar(
        select(LearningSession).where(
            LearningSession.project_id == project_id,
            LearningSession.id == session_id,
        )
    )
    if session is not None and _is_session_expired(session, datetime.now(UTC)):
        db.delete(session)
        db.commit()
        session = None
    if session is None:
        raise LearningNotFoundError("LEARNING_SESSION_NOT_FOUND", "학습 세션을 찾을 수 없습니다.")
    return session


def _serialize_question(q: LearningQuestion) -> dict[str, Any]:
    snap = q.grounding_snapshot_json or {}
    return {
        "question_id": q.id,
        "question_key": q.question_key,
        "order_index": q.order_index,
        "level": q.level,
        "scope": q.scope,
        "prompt_version": q.prompt_version,
        "question": q.question_text,
        "baseline_commit": q.baseline_commit,
        "status": q.status,
        "attempt_count": q.attempt_count,
        "grounding": {
            "evidence_ids": snap.get("evidence_ids", []),
            "event_ids": snap.get("event_ids", []),
            "decision_id": snap.get("decision_id"),
            "files": snap.get("files", []),
            "answer_grounding": snap.get("answer_grounding", "evidence"),
        },
    }


def _build_bounded_llm_context(
    *,
    question_text: str,
    masked_answer: str,
    evidences: list[Evidence],
    max_chars: int,
    max_tokens: int,
) -> tuple[str, int, int]:
    """Build context = question + answer + 2..5 masked evidences, strictly capped."""
    ev_lines: list[str] = []
    for ev in evidences[:_MAX_EVIDENCE_PER_ANSWER]:
        excerpt = mask_sensitive_text(ev.safe_excerpt or "")[:240]
        ev_lines.append(f"- [{ev.id}] ({mask_sensitive_text(ev.locator)}) {excerpt}")
    ev_block = "\n".join(ev_lines) if ev_lines else "- (근거 없음)"
    raw_prompt = (
        f"[QUESTION]\n{question_text[:400]}\n\n"
        f"[USER_ANSWER]\n{masked_answer[:800]}\n\n"
        f"[EVIDENCE_EXCERPTS]\n{ev_block}"
    )
    capped = raw_prompt[:max_chars]
    if estimate_tokens(capped) > max_tokens:
        capped = capped[: max_tokens * 4]
        while capped and estimate_tokens(capped) > max_tokens:
            capped = capped[:-1]
    return capped, len(capped), estimate_tokens(capped)


def _evaluate_rule_coverage(
    *,
    masked_answer: str,
    expected_points: list[str],
    evidences: list[Evidence],
    scope: str,
) -> tuple[LearningState, list[str], list[str], bool, bool]:
    """Deterministic rule evaluation before optional LLM fallback.

    Returns (state, confirmed, missing, contradiction_detected, is_uncertain).
    """
    normalized = masked_answer.strip()
    lowered = normalized.lower()

    if not normalized or lowered in _NO_ANSWER_MARKERS or len(normalized) < 4:
        return LearningState.NEEDS_LEARNING, [], list(expected_points), False, False

    if not evidences and scope != "what_if":
        # Grounded evidence deleted or missing: cannot confirm EXPLAINABLE
        return LearningState.NEEDS_LEARNING, [], list(expected_points), False, False

    confirmed: list[str] = []
    missing: list[str] = []
    for pt in expected_points:
        if pt.lower() in lowered:
            confirmed.append(pt)
        else:
            missing.append(pt)

    # Negation markers: decisive contradiction only when the answer confirms none of the
    # grounded points. "Redis는 사용하지 않고 SQLite를 썼다" mentions a grounded point and
    # negates something else, so it goes to normal coverage (uncertain -> optional LLM).
    contradiction_markers = ("사용하지 않", "전혀 없", "무관하", "never used", "not used at all")
    has_negation = any(marker in lowered for marker in contradiction_markers)
    if has_negation and expected_points and not confirmed:
        return LearningState.NEEDS_LEARNING, [], list(expected_points), True, False
    if has_negation and missing:
        state = LearningState.PARTIAL_UNDERSTANDING
        return state, confirmed, missing, False, True

    if scope == "what_if":
        if confirmed and not missing:
            return LearningState.PARTIAL_UNDERSTANDING, confirmed, [], False, False
        if len(normalized) >= 15:
            return LearningState.PARTIAL_UNDERSTANDING, confirmed, missing, False, True
        return LearningState.NEEDS_LEARNING, confirmed, missing, False, False

    if expected_points and len(confirmed) == len(expected_points):
        # TC-68 (owner approval P2): naming every key point is not an explanation — an answer
        # that only strings hinted keywords together reached EXPLAINABLE. Rules cap at
        # PARTIAL_UNDERSTANDING (all points mentioned) and stay LLM-eligible, so only a model
        # judgement can grant EXPLAINABLE.
        return LearningState.PARTIAL_UNDERSTANDING, confirmed, [], False, True

    if not confirmed and len(normalized) < 30:
        return LearningState.NEEDS_LEARNING, [], missing, False, False

    # Partial coverage or substantive answer with missing exact keywords -> uncertain (LLM eligible)
    state = LearningState.PARTIAL_UNDERSTANDING if confirmed else LearningState.NEEDS_LEARNING
    return state, confirmed, missing, False, True


_QUOTE_CHARS = 120
_MAX_EVENTS_FOR_QUESTIONS = 500  # bounded read; ordering by log position happens after it


_TOOL_MARKER_RE = re.compile(r"\[도구 호출[^\]]*\]")
_QUOTE_MIN_CHARS = 8  # same floor as a verify_claim support quote; drops replies like "응"


def _record_quotes(
    evidences: list[Evidence], *, keywords: list[str] | None = None, limit: int = 2
) -> list[str]:
    """Short masked excerpts of the grounding evidence: what the record itself says (C04).

    Lines that contain the question's key points come first; one-word replies are skipped
    (seed check: the first grounding excerpt of the demo decision was "응").
    """
    keys = [k for k in (keywords or []) if k]
    lines: list[tuple[int, int, str]] = []
    for order, ev in enumerate(evidences):
        text = " ".join(mask_sensitive_text(ev.safe_excerpt or "").split())
        if len(text) < _QUOTE_MIN_CHARS or _TOOL_MARKER_RE.fullmatch(text):
            continue  # TC-68: "[도구 호출: Edit]" is a server marker, not what the record says
        hits = sum(1 for k in keys if k in text)
        short = text if len(text) <= _QUOTE_CHARS else text[: _QUOTE_CHARS - 1] + "…"
        lines.append((-hits, order, short))
    if any(neg < 0 for neg, _, _ in lines):
        # When some lines carry the key points, quote only those: a keyword-free line here was
        # the decision's mis-linked problem text in the demo seed (O-31), not a reason.
        lines = [line for line in lines if line[0] < 0]
    return [text for _, _, text in sorted(lines)[:limit]]


_RECORD_NOTICE = (
    "기록이 말하는 내용입니다. 정답 판정이 아니며, 결정 이유가 기록에 없으면 인용에도 나오지 "
    "않습니다."
)
_CLOSING_ACTIONS = {
    NextAction.NEXT_QUESTION,
    NextAction.COUNTERFACTUAL,
    NextAction.SESSION_COMPLETE,
    NextAction.BUDGET_STOP,
}
_RECORD_ACTIONS = _CLOSING_ACTIONS | {NextAction.REVIEW_DONE}
_MAX_REVIEWS_PER_QUESTION = 2


def build_record_answer(db: Session, project_id: str, question: LearningQuestion) -> dict[str, Any]:
    """What the record says for a question, revealed once the question is closed (TC-68 P2).

    Only stored, masked material: the decision's text, alternatives and constraints, and up to
    three grounding excerpts ranked by the question's key points. Nothing is generated.
    """
    snap = question.grounding_snapshot_json or {}
    eids = [str(e) for e in snap.get("evidence_ids", [])][:_MAX_EVIDENCE_PER_ANSWER]
    evs = (
        list(
            db.scalars(
                select(Evidence).where(Evidence.project_id == project_id, Evidence.id.in_(eids))
            )
        )
        if eids
        else []
    )
    evs.sort(key=lambda ev: eids.index(ev.id))
    keys = [str(p) for p in snap.get("expected_points", [])]
    quotes: list[dict[str, str]] = []
    for text in _record_quotes(evs, keywords=keys, limit=3):
        src = next(
            (ev for ev in evs if text.rstrip("…") in " ".join((ev.safe_excerpt or "").split())),
            None,
        )
        quotes.append({"evidence_id": src.id if src else "", "excerpt": text})
    decision = alternatives = constraints = None
    if snap.get("decision_id"):
        dec = db.get(DecisionRecord, str(snap["decision_id"]))
        if dec is not None and dec.project_id == project_id:
            decision = mask_sensitive_text(dec.decision)[:200]
            alternatives = [mask_sensitive_text(str(a))[:150] for a in (dec.alternatives or [])][:3]
            constraints = [mask_sensitive_text(str(c))[:150] for c in (dec.constraints or [])][:3]
    return {
        "question_id": question.id,
        "decision": decision,
        "alternatives": alternatives or [],
        "constraints": constraints or [],
        "quotes": quotes,
        "notice": _RECORD_NOTICE,
    }


class QuestionNotClosedError(RuntimeError):
    """The record answer of a question is revealed only after the learner has worked on it."""


def get_record_answer_service(
    db: Session, *, project_id: str, session_id: str, question_id: str
) -> dict[str, Any]:
    """Read-only review of a finished question (local SCR-04, TC-68 P3).

    A question counts as finished when it has at least one attempt and is no longer the
    current question (or the session has ended). Unseen questions stay hidden, so the screen
    cannot be used to read answers before trying.
    """
    session = _get_live_session(db, project_id=project_id, session_id=session_id)
    question = db.scalar(
        select(LearningQuestion).where(
            LearningQuestion.session_id == session.id, LearningQuestion.id == question_id
        )
    )
    if question is None:
        raise LearningNotFoundError("LEARNING_QUESTION_NOT_FOUND", "학습 질문을 찾을 수 없습니다.")
    attempted = db.scalar(
        select(LearningAttempt.id).where(
            LearningAttempt.session_id == session.id, LearningAttempt.question_id == question.id
        ).limit(1)
    )
    current = (session.states_json or {}).get("current_question_id")
    ended = session.status != SessionStatus.ACTIVE.value
    if attempted is None or (question.id == current and not ended):
        raise QuestionNotClosedError("아직 끝나지 않은 질문의 기록 답안은 볼 수 없습니다.")
    return build_record_answer(db, project_id, question)


def _build_feedback_text(
    *,
    next_action: NextAction,
    action: LearningAction,
    final_state: LearningState,
    scope: str,
    confirmed: list[str],
    missing: list[str],
    quotes: list[str],
    constraint: str | None,
    llm_feedback: str | None = None,
) -> str:
    """Server feedback for one learning step (TC-68 owner review, approval 1·2·3+[A]).

    Each hint step is a question built only from stored grounding (masked excerpts, the
    recorded constraint), so the learner sees what the record says and is asked to reason
    about it; a skip or a move after a failed question never reads as a correct answer.
    """
    if next_action == NextAction.REVIEW_DONE:
        if final_state == LearningState.EXPLAINABLE:
            verdict = "기록과 대조한 평가에서 설명이 확인됐습니다."
        elif final_state == LearningState.PARTIAL_UNDERSTANDING and not missing:
            verdict = (
                "핵심 요소를 모두 언급했습니다(규칙 대조 — 설명이 맞는지까지는 판정하지 않습니다)."
            )
        else:
            gap_now = ", ".join(missing[:4]) if missing else "핵심 근거"
            verdict = f"아직 빠진 요소가 있습니다({gap_now}). 함께 보내는 기록과 비교해 보세요."
        return f"복습 답변: {verdict} 진행 중인 질문은 그대로입니다."
    advancing = next_action in {NextAction.NEXT_QUESTION, NextAction.COUNTERFACTUAL}
    where = (
        "가정 변경 질문으로 넘어갑니다." if next_action == NextAction.COUNTERFACTUAL
        else "다음 질문으로 넘어갑니다."
    )
    if action == LearningAction.SKIP:
        if advancing:
            return f"이 질문을 건너뛰었습니다(평가하지 않음). {where}"
        if next_action == NextAction.SESSION_COMPLETE:
            return "이 질문을 건너뛰었습니다(평가하지 않음). 세션의 모든 질문을 마쳤습니다."
    if llm_feedback and next_action not in {NextAction.BUDGET_STOP}:
        return mask_sensitive_text(llm_feedback)[:600]

    gap = ", ".join(missing[:4]) if missing else "핵심 근거"
    # A hint/explain request carries no answer, so "missing" is every key point; call them the
    # record's key points instead of telling the learner they left out what they just said.
    gap_label = "기록상 핵심 요소" if action in {LearningAction.HINT, LearningAction.EXPLAIN} else (
        "빠진 부분"
    )
    record = " / ".join(f"“{q}”" for q in quotes)
    covered = (
        final_state == LearningState.PARTIAL_UNDERSTANDING
        and not missing
        and action == LearningAction.ANSWER
    )
    succeeded = final_state == LearningState.EXPLAINABLE or covered
    if next_action == NextAction.CONCEPT_HINT:
        target = missing[0] if missing else "핵심 개념"
        prefix = f"'{', '.join(confirmed[:2])}'까지는 기록과 맞습니다. " if confirmed else ""
        return (
            f"{prefix}질문으로 좁혀 볼게요. 이 질문에서 '{target}'은(는) 어떤 역할을 하나요? "
            "그것이 없다면 무엇이 달라질까요?"
        )
    if next_action == NextAction.EVIDENCE_HINT:
        if quotes:
            return (
                f"기록 한 줄을 보여 드릴게요: “{quotes[0]}”. 이 기록에 따르면 왜 그렇게 했다고 "
                f"볼 수 있을까요? {gap_label}({gap})은 이 기록과 어떻게 이어지나요?"
            )
        return f"관련 기록을 떠올려 보세요. {gap_label}({gap})은 무엇과 이어지나요?"
    if next_action == NextAction.EXPLAIN_AND_REVERIFY:
        head = f"핵심 설명(기록 기준): {record}." if record else "핵심 설명(기록 기준):"
        if missing:
            head += f" 기록상 핵심 요소는 {gap}입니다."
        if constraint:
            ask = (
                f" 생각해 볼 질문: 기록된 제약 '{constraint}'이(가) 없었다면 같은 선택을 "
                "했을까요? 이 기록을 바탕으로 자신의 말로 다시 설명해 주세요."
            )
        else:
            ask = (
                " 생각해 볼 질문: 이 기록이 말하는 이유가 없었다면 결과는 어떻게 달라졌을까요? "
                "자신의 말로 다시 설명해 주세요."
            )
        return (head + ask)[:700]
    if advancing and not succeeded:
        core = f" 기록의 핵심: {record.split(' / ')[0]}." if record else ""
        return f"이 질문은 '학습 필요'로 남기고 {where}{core} 나중에 다시 도전해 보세요."
    if next_action == NextAction.BUDGET_STOP:
        core = f" 기록의 핵심: {record.split(' / ')[0]}." if record else ""
        return f"학습 시도 또는 예산 상한에 도달하여 세션을 종료합니다.{core}"
    if covered and final_state != LearningState.EXPLAINABLE:
        tail = where if advancing else "세션의 모든 질문을 마쳤습니다."
        return (
            "핵심 요소를 모두 언급했습니다(규칙 대조 — 설명이 맞는지까지는 판정하지 않습니다). "
            f"함께 보내는 기록과 자신의 설명을 비교해 보세요. {tail}"
        )
    if next_action == NextAction.COUNTERFACTUAL:
        return "기록과 대조한 평가에서 설명이 확인됐습니다. 이어서 가정 변경 질문으로 넘어갑니다."
    if next_action == NextAction.NEXT_QUESTION:
        return "기록과 대조한 평가에서 설명이 확인됐습니다. 다음 질문으로 넘어갑니다."
    return "세션의 모든 질문을 완료했습니다."


def submit_learning_answer_service(
    db: Session,
    settings: Settings,
    *,
    project_id: str,
    session_id: str,
    question_id: str,
    answer: str = "",
    action: str = "answer",
    idempotency_key: str | None = None,
    expected_attempt_version: int | None = None,
    llm_client_override: LLMClient | None = None,
    reserve_llm_call: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Evaluate a learning answer with bounded evidence/context and server state machine.

    reserve_llm_call: optional shared-quota reservation (contest daily LLM limits). It runs
    right before the single LLM call; when it returns False the answer is graded by the
    deterministic rules alone (no error, no LLM call) instead of failing the learner.
    """
    started = time.perf_counter()

    # 1. Size, action validation, and immediate masking
    try:
        parsed_action = LearningAction(action.strip().lower())
    except ValueError as exc:
        raise LearningValidationError(
            "action은 answer, hint, explain, skip, review 중 하나여야 합니다."
        ) from exc

    if len(answer) > settings.learning_answer_max_chars:
        raise AnswerTooLargeError(
            f"답변 길이가 상한({settings.learning_answer_max_chars}자)을 초과했습니다."
        )

    masked_answer = _mask_and_redact(answer, settings)
    answer_digest = hashlib.sha256(masked_answer.strip().encode("utf-8")).hexdigest()
    answer_excerpt = masked_answer.strip()[:_EXCERPT_MAX_CHARS]
    clean_idem = idempotency_key.strip() if idempotency_key and idempotency_key.strip() else None

    # 2. Ownership & baseline validation
    project = db.get(Project, project_id)
    if project is None:
        raise LearningNotFoundError("PROJECT_NOT_FOUND", "프로젝트를 찾을 수 없습니다.")

    session = _get_live_session(db, project_id=project_id, session_id=session_id)

    question = db.scalar(
        select(LearningQuestion).where(
            LearningQuestion.project_id == project_id,
            LearningQuestion.session_id == session_id,
            LearningQuestion.id == question_id,
        )
    )
    if question is None:
        raise LearningNotFoundError("LEARNING_QUESTION_NOT_FOUND", "학습 질문을 찾을 수 없습니다.")

    if (
        session.baseline_commit != project.baseline_commit
        or question.baseline_commit != project.baseline_commit
    ):
        raise BaselineMismatchError(
            "프로젝트의 기준 커밋이 변경되어 기존 학습 세션을 계속할 수 없습니다."
        )

    # 3. Idempotency check (0 attempts, 0 LLM calls on replay)
    has_repo = has_valid_repository(project)
    if clean_idem is not None:
        existing = db.scalar(
            select(LearningAttempt).where(
                LearningAttempt.session_id == session.id,
                LearningAttempt.idempotency_key == clean_idem,
            )
        )
        if existing is not None:
            if (
                existing.question_id != question.id
                or existing.answer_digest != answer_digest
                or existing.action != parsed_action.value
            ):
                raise IdempotencyConflictError(
                    "동일한 idempotency_key로 다른 질문 또는 답변을 제출할 수 없습니다."
                )
            return _attempt_replay(existing, session, has_repo=has_repo, db=db, question=question)

    # 4. Session & question budget check + attempt_version binding
    is_review = parsed_action == LearningAction.REVIEW
    current_qid = (session.states_json or {}).get("current_question_id")
    if is_review:
        # TC-68 review answer: only a question the learner already worked on and left (or any
        # attempted question once the session ended); it never moves the session, so it cannot
        # be used to jump ahead or steer the session.
        session_ended = session.status != SessionStatus.ACTIVE.value
        if question.attempt_count == 0 or (question.id == current_qid and not session_ended):
            raise QuestionNotClosedError(
                "복습 답변은 이미 풀고 지나간 질문에만 할 수 있습니다. 현재 질문은 그대로 답하세요."
            )
        review_count = db.scalar(
            select(func.count(LearningAttempt.id)).where(
                LearningAttempt.session_id == session.id,
                LearningAttempt.question_id == question.id,
                LearningAttempt.action == LearningAction.REVIEW.value,
            )
        )
        if int(review_count or 0) >= _MAX_REVIEWS_PER_QUESTION:
            raise LearningValidationError(
                f"복습 답변은 질문마다 {_MAX_REVIEWS_PER_QUESTION}회까지 할 수 있습니다."
            )
    else:
        if session.status != SessionStatus.ACTIVE.value:
            raise SessionClosedError("이미 종료된 학습 세션입니다.")

        # Harness binding: only the question the server handed out may be answered. Without
        # this a host could jump to any question (e.g. a what_if) and steer the session itself.
        if current_qid and question.id != current_qid:
            raise QuestionNotCurrentError(
                "현재 학습 질문이 아닙니다. 서버가 안내한 질문(next_question_id)에 답하세요."
            )

    if expected_attempt_version is not None and expected_attempt_version != question.attempt_count:
        raise IdempotencyConflictError("질문 시도 버전(attempt_version)이 일치하지 않습니다.")

    budgets = dict(session.budgets_json or {})
    max_attempts = int(
        budgets.get("max_attempts_per_question", settings.learning_max_attempts_per_question)
    )
    max_llm_calls = int(budgets.get("max_llm_calls", settings.learning_max_llm_calls_per_session))
    llm_calls_used = int(budgets.get("llm_calls_used", 0))
    max_ctx_chars = int(budgets.get("max_context_chars", settings.learning_context_max_chars))
    max_ctx_tokens = int(budgets.get("max_context_tokens", settings.learning_context_max_tokens))

    if not is_review and question.attempt_count >= max_attempts + 1:
        raise SessionClosedError("이 질문의 최대 시도 횟수를 초과했습니다.")

    next_attempt_no = question.attempt_count + 1

    # 5. Fetch ONLY 2~5 grounded evidences + last attempt + next unassessed question (O(1) SQL)
    snapshot = question.grounding_snapshot_json or {}
    snap_eids = [str(eid) for eid in snapshot.get("evidence_ids", [])][:_MAX_EVIDENCE_PER_ANSWER]
    fetched_evidences: list[Evidence] = []
    if snap_eids:
        fetched_evidences = list(
            db.scalars(
                select(Evidence)
                .where(Evidence.project_id == project_id, Evidence.id.in_(snap_eids))
                .limit(_MAX_EVIDENCE_PER_ANSWER)
            ).all()
        )
    source_kinds: dict[str, str] = {}
    if fetched_evidences:
        src_ids = list({ev.source_id for ev in fetched_evidences})
        rows = db.execute(
            select(Source.id, Source.kind).where(
                Source.project_id == project_id, Source.id.in_(src_ids)
            )
        ).all()
        source_kinds = {sid: kind for sid, kind in rows}

    last_attempt = db.scalar(
        select(LearningAttempt)
        .where(
            LearningAttempt.session_id == session.id,
            LearningAttempt.question_id == question.id,
        )
        .order_by(LearningAttempt.attempt_no.desc())
        .limit(1)
    )
    prev_next_action = last_attempt.next_action if last_attempt is not None else None

    # Next = first never-attempted question. Filtering on status UNASSESSED alone re-served
    # skipped questions (skip keeps UNASSESSED), so two skips could alternate forever.
    next_q = db.scalar(
        select(LearningQuestion)
        .where(
            LearningQuestion.session_id == session.id,
            LearningQuestion.id != question.id,
            LearningQuestion.attempt_count == 0,
        )
        .order_by(LearningQuestion.order_index.asc())
        .limit(1)
    )

    # 6. Rule coverage evaluation
    expected_points = [str(p) for p in snapshot.get("expected_points", [])]
    contradiction_detected = False
    llm_used = False
    llm_feedback: str | None = None
    ctx_chars = 0
    ctx_tokens = 0

    if parsed_action in {LearningAction.HINT, LearningAction.EXPLAIN, LearningAction.SKIP}:
        eval_state = LearningState.NEEDS_LEARNING
        confirmed: list[str] = []
        missing = list(expected_points)
        uncertain = False
    else:
        eval_state, confirmed, missing, contradiction_detected, uncertain = _evaluate_rule_coverage(
            masked_answer=masked_answer,
            expected_points=expected_points,
            evidences=fetched_evidences,
            scope=question.scope,
        )

    # 7. Optional 1-call structured LLM (only when uncertain and budget & consent allow)
    consent = resolve_project_consent(project)
    llm_allowed = llm_client_override is not None or can_send_to_third_party_llm(settings, consent)
    if (
        uncertain
        and llm_allowed
        and llm_calls_used < max_llm_calls
        and reserve_llm_call is not None
        and not reserve_llm_call()
    ):
        llm_allowed = False  # shared daily quota exhausted: rule-only grading
    if uncertain and llm_allowed and llm_calls_used < max_llm_calls:
        prompt_ctx, ctx_chars, ctx_tokens = _build_bounded_llm_context(
            question_text=question.question_text,
            masked_answer=masked_answer,
            evidences=fetched_evidences,
            max_chars=max_ctx_chars,
            max_tokens=max_ctx_tokens,
        )
        try:
            client = build_llm_client(
                settings,
                context=LLMProjectContext(
                    is_real_project_data=True,
                    external_transfer_consent=(
                        True if llm_client_override is not None else consent.allows_third_party_llm
                    ),
                    redaction_file=settings.redaction_file,
                    max_excerpt_chars=max_ctx_chars,
                    max_excerpt_tokens=max_ctx_tokens,
                ),
                inner_override=llm_client_override,
            )
            resp = client.generate(
                LLMRequest(
                    prompt_version=_LEARNING_PROMPT_VERSION,
                    system_prompt=(
                        "You are a Socratic project evaluator. Return JSON matching the schema. "
                        "Cite only provided evidence_ids. Never fabricate facts or scores."
                    ),
                    user_prompt=prompt_ctx,
                    response_schema=LLMSocraticEvalCandidate.model_json_schema(),
                    max_tokens=min(512, max_ctx_tokens),
                )
            )
            raw_obj = resp.parsed if resp.parsed is not None else json.loads(resp.content)
            candidate = LLMSocraticEvalCandidate.model_validate(raw_obj)
            llm_used = True
            llm_calls_used += 1
            (
                eval_state,
                confirmed,
                missing,
                _valid_eids,
                contradiction_detected,
            ) = filter_llm_candidate_by_grounding(
                candidate,
                fetched_evidence_ids={ev.id for ev in fetched_evidences},
                scope=question.scope,
            )
            llm_feedback = candidate.hint_or_feedback or None
        except (
            TimeoutError,
            GeminiResponseError,
            DailyQuotaExhaustedError,
            SensitiveDataBlockedError,
            ValidationError,
            json.JSONDecodeError,
            ValueError,
            RuntimeError,
        ) as exc:
            # Failure keeps session 100% immutable!
            db.rollback()
            err_code = (
                "LLM_QUOTA_EXCEEDED"
                if isinstance(exc, DailyQuotaExhaustedError)
                else "LLM_EVALUATION_UNAVAILABLE"
            )
            _emit_learning_trace(
                settings,
                project_id=project.id,
                session_id=session.id,
                step="llm_call",
                result_status="error",
                safe_args={"question_key": question.question_key, "attempt_no": next_attempt_no},
                attempt=next_attempt_no,
                latency_ms=int((time.perf_counter() - started) * 1000),
                llm_calls_used=llm_calls_used,
                llm_calls_limit=max_llm_calls,
                tokens_used=ctx_tokens,
                tokens_limit=max_ctx_tokens,
                error_code=err_code,
            )
            raise LearningLLMFailureError(
                err_code,
                "구조화 평가 호출에 실패하여 세션 상태를 변경하지 않았습니다.",
            ) from exc

    # 8. Server state transition (no monotonic promotion, what_if restricted)
    session_budget_exhausted = (
        uncertain and llm_allowed and llm_calls_used >= max_llm_calls and not llm_used
    )
    if is_review:
        # Graded like an answer (same rule cap / optional model), without the hint ladder and
        # without moving the session: the current question and session status stay as they are.
        final_state = eval_state
        if question.scope == "what_if" and final_state == LearningState.EXPLAINABLE:
            final_state = LearningState.PARTIAL_UNDERSTANDING
        next_action = NextAction.REVIEW_DONE
        session_status = SessionStatus(session.status)
    else:
        final_state, next_action, session_status = compute_next_action_and_state(
            scope=question.scope,
            action=parsed_action,
            evaluated_state=eval_state,
            attempt_no=next_attempt_no,
            max_attempts_per_question=max_attempts,
            prev_next_action=prev_next_action,
            has_next_question=next_q is not None,
            next_question_scope=next_q.scope if next_q is not None else None,
            session_budget_exhausted=session_budget_exhausted,
            missing_points=missing,
            contradiction_detected=contradiction_detected,
        )

    evidence_refs = [
        {
            "evidence_id": ev.id,
            "locator": mask_sensitive_text(ev.locator),
            "source_type": source_kinds.get(ev.source_id, "unknown"),
        }
        for ev in fetched_evidences[:_MAX_EVIDENCE_PER_ANSWER]
    ]
    constraint: str | None = None
    if snapshot.get("decision_id"):
        dec_row = db.get(DecisionRecord, str(snapshot["decision_id"]))
        if dec_row is not None and dec_row.project_id == project.id:
            recorded = [str(c).strip() for c in (dec_row.constraints or []) if str(c).strip()]
            constraint = mask_sensitive_text(recorded[0])[:100] if recorded else None
    feedback_text = _build_feedback_text(
        next_action=next_action,
        action=parsed_action,
        final_state=final_state,
        scope=question.scope,
        confirmed=confirmed,
        missing=missing,
        quotes=_record_quotes(fetched_evidences, keywords=expected_points),
        constraint=constraint,
        llm_feedback=llm_feedback,
    )

    now = datetime.now(UTC)
    attempt_row = LearningAttempt(
        project_id=project.id,
        session_id=session.id,
        question_id=question.id,
        attempt_no=next_attempt_no,
        action=parsed_action.value,
        idempotency_key=clean_idem,
        answer_excerpt_masked=answer_excerpt,
        answer_digest=answer_digest,
        assessment=final_state.value,
        confirmed_json=confirmed,
        missing_json=missing,
        next_action=next_action.value,
        feedback_text=feedback_text,
        evidence_refs_json=evidence_refs,
        llm_used=llm_used,
        created_at=now,
    )
    db.add(attempt_row)

    if parsed_action in {LearningAction.HINT, LearningAction.EXPLAIN}:
        # Asking for a hint/explanation is not an answer: keep the last assessed state so an
        # unanswered question stays UNASSESSED (distinct from NEEDS_LEARNING).
        final_state = LearningState(question.status)
        attempt_row.assessment = final_state.value

    if parsed_action == LearningAction.SKIP and question.status != LearningState.UNASSESSED.value:
        pass  # TC-68: a skip is not an assessment; keep the label the last answer earned
    else:
        question.status = final_state.value
    question.attempt_count = next_attempt_no

    budgets["llm_calls_used"] = llm_calls_used
    budgets["total_attempts"] = int(budgets.get("total_attempts", 0)) + 1
    if ctx_chars:
        budgets["last_context_chars"] = ctx_chars
        budgets["last_context_tokens"] = ctx_tokens
    session.budgets_json = budgets

    states = dict(session.states_json or {})
    q_states = dict(states.get("questions", {}))
    q_states[question.question_key] = final_state.value
    states["questions"] = q_states

    # flush() inside the try: a concurrent duplicate (idempotency key or attempt_no) is raised
    # at the first flush, not at commit, and must still map to replay/409 instead of a 500.
    try:
        # Query only (scope, status) pairs of this session's questions (bounded <= max_questions)
        db.flush()
        all_q_pairs = db.execute(
            select(LearningQuestion.scope, LearningQuestion.status).where(
                LearningQuestion.session_id == session.id
            )
        ).all()
        states["overall"] = compute_overall_session_state([(sc, st) for sc, st in all_q_pairs])
        if is_review:
            next_question_id: str | None = current_qid
            termination_reason: str | None = states.get("termination_reason")
        elif session_status != SessionStatus.ACTIVE:
            next_question_id = None
            termination_reason = (
                "budget_stop"
                if next_action == NextAction.BUDGET_STOP
                else "all_questions_completed"
            )
        elif next_q is not None and next_action in {
            NextAction.NEXT_QUESTION,
            NextAction.COUNTERFACTUAL,
        }:
            next_question_id = next_q.id
            termination_reason = None
        else:
            next_question_id = question.id  # hint / explain ladder stays on this question
            termination_reason = None
        states["current_question_id"] = next_question_id
        states["termination_reason"] = termination_reason
        session.states_json = states
        session.status = session_status.value
        if next_q is not None and next_action in {
            NextAction.NEXT_QUESTION,
            NextAction.COUNTERFACTUAL,
        }:
            session.current_level = next_q.level
        session.updated_at = now
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        if clean_idem is not None:
            # A concurrent request with the same key committed first: replay its result.
            stored = db.scalar(
                select(LearningAttempt).where(
                    LearningAttempt.session_id == session.id,
                    LearningAttempt.idempotency_key == clean_idem,
                )
            )
            if (
                stored is not None
                and stored.question_id == question.id
                and stored.answer_digest == answer_digest
                and stored.action == parsed_action.value
            ):
                return _attempt_replay(
                    stored, session, has_repo=has_repo, db=db, question=question
                )
        raise IdempotencyConflictError("중복 요청 또는 시도 번호 충돌이 발생했습니다.") from exc

    trace_status = (
        "budget_stop"
        if next_action == NextAction.BUDGET_STOP
        else ("success" if final_state == LearningState.EXPLAINABLE else "retry")
    )
    _emit_learning_trace(
        settings,
        project_id=project.id,
        session_id=session.id,
        step="terminate" if session_status != SessionStatus.ACTIVE else "verify",
        result_status=trace_status,
        safe_args={
            "question_key": question.question_key,
            "attempt_no": next_attempt_no,
            "assessment": final_state.value,
            "next_action": next_action.value,
            "llm_used": llm_used,
            "evidence_count": len(evidence_refs),
            "context_chars": ctx_chars,
            "context_tokens": ctx_tokens,
        },
        attempt=next_attempt_no,
        latency_ms=int((time.perf_counter() - started) * 1000),
        llm_calls_used=llm_calls_used,
        llm_calls_limit=max_llm_calls,
        tokens_used=ctx_tokens,
        tokens_limit=max_ctx_tokens,
        evidence_refs=[ref["evidence_id"] for ref in evidence_refs],
    )

    return {
        "session_id": session.id,
        "question_id": question.id,
        "attempt_no": next_attempt_no,
        "action": parsed_action.value,
        "assessment": final_state.value,
        "confirmed": confirmed,
        "missing": missing,
        "next_action": next_action.value,
        "feedback": feedback_text,
        "evidence_refs": evidence_refs,
        "session_status": session.status,
        "termination_reason": termination_reason,
        "allowed_next_tools": _compute_allowed_next_tools(session.status, has_repo=has_repo),
        "next_question_id": next_question_id,
        "llm_used": llm_used,
        "idempotent_reused": False,
        "budgets": session.budgets_json,
        "record_answer": (
            build_record_answer(db, project.id, question)
            if next_action in _RECORD_ACTIONS
            else None
        ),
    }


def _attempt_replay(
    attempt: LearningAttempt,
    session: LearningSession,
    *,
    has_repo: bool = False,
    db: Session | None = None,
    question: LearningQuestion | None = None,
) -> dict[str, Any]:
    """Stored result for an idempotent replay (0 new attempts, 0 LLM calls)."""
    return {
        "session_id": session.id,
        "question_id": attempt.question_id,
        "attempt_no": attempt.attempt_no,
        "action": attempt.action,
        "assessment": attempt.assessment,
        "confirmed": attempt.confirmed_json,
        "missing": attempt.missing_json,
        "next_action": attempt.next_action,
        "feedback": attempt.feedback_text,
        "evidence_refs": attempt.evidence_refs_json,
        "session_status": session.status,
        "termination_reason": (session.states_json or {}).get("termination_reason"),
        "allowed_next_tools": _compute_allowed_next_tools(session.status, has_repo=has_repo),
        "next_question_id": (session.states_json or {}).get("current_question_id"),
        "llm_used": attempt.llm_used,
        "idempotent_reused": True,
        "budgets": session.budgets_json,
        "record_answer": (
            build_record_answer(db, session.project_id, question)
            if db is not None
            and question is not None
            and attempt.next_action in {a.value for a in _RECORD_ACTIONS}
            else None
        ),
    }


def get_learning_session_service(
    db: Session,
    *,
    project_id: str,
    session_id: str,
    history_limit: int = _DEFAULT_HISTORY_LIMIT,
) -> dict[str, Any]:
    """Return session state, bounded questions, and minimal masked attempt history."""
    session = _get_live_session(db, project_id=project_id, session_id=session_id)

    capped_limit = max(1, min(history_limit, _MAX_HISTORY_LIMIT))
    questions = db.scalars(
        select(LearningQuestion)
        .where(
            LearningQuestion.project_id == project_id,
            LearningQuestion.session_id == session_id,
        )
        .order_by(LearningQuestion.order_index.asc())
    ).all()

    recent_attempts = db.scalars(
        select(LearningAttempt)
        .where(
            LearningAttempt.project_id == project_id,
            LearningAttempt.session_id == session_id,
        )
        .order_by(LearningAttempt.created_at.desc(), LearningAttempt.attempt_no.desc())
        .limit(capped_limit)
    ).all()

    project = db.get(Project, project_id)
    has_repo = has_valid_repository(project) if project is not None else False
    return {
        "session_id": session.id,
        "project_id": session.project_id,
        "baseline_commit": session.baseline_commit,
        "mode": session.mode,
        "goal": session.goal,
        "status": session.status,
        "current_level": session.current_level,
        "states": session.states_json,
        "budgets": session.budgets_json,
        "termination_reason": (session.states_json or {}).get("termination_reason"),
        "allowed_next_tools": _compute_allowed_next_tools(session.status, has_repo=has_repo),
        "retention_expires_at": session.retention_expires_at,
        "questions": [_serialize_question(q) for q in questions],
        "recent_attempts": [
            {
                "question_id": att.question_id,
                "attempt_no": att.attempt_no,
                "action": att.action,
                "answer_excerpt_masked": att.answer_excerpt_masked,
                "answer_digest": att.answer_digest,
                "assessment": att.assessment,
                "confirmed": att.confirmed_json,
                "missing": att.missing_json,
                "next_action": att.next_action,
                "evidence_refs": att.evidence_refs_json,
                "llm_used": att.llm_used,
                "created_at": att.created_at,
            }
            for att in recent_attempts
        ],
    }


def delete_learning_session_service(
    db: Session,
    *,
    project_id: str,
    session_id: str,
) -> bool:
    """Hard-delete a learning session (cascades to questions and attempts)."""
    session = db.scalar(
        select(LearningSession).where(
            LearningSession.project_id == project_id,
            LearningSession.id == session_id,
        )
    )
    if session is None:
        return False
    db.delete(session)
    db.commit()
    return True


def cleanup_expired_learning_sessions(
    db: Session,
    *,
    now: datetime | None = None,
) -> int:
    """Delete expired learning sessions whose retention_expires_at has passed."""
    cutoff = now or datetime.now(UTC)
    stmt = delete(LearningSession).where(
        LearningSession.retention_expires_at.is_not(None),
        LearningSession.retention_expires_at <= cutoff,
    )
    result = db.execute(stmt)
    db.commit()
    return int(result.rowcount or 0)
