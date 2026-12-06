"""Dynamic bounded investigation loop with TraceSink and semantic verification (T01-16)."""

from __future__ import annotations

import uuid
from collections import deque
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from app.agent.event_extractor import (
    EventExtractionError,
    ExtractedEvent,
    extract_events_structured,
)
from app.agent.harness import BudgetTracker, ExecutionBudget, RunState, transition_state
from app.agent.semantic_verifier import SemanticVerificationOutput, verify_claim_semantics
from app.domain.source_kinds import (
    SOURCE_GROUP_CONVERSATION_LOG,
    SOURCE_GROUP_GIT_CODE,
    SOURCE_GROUP_REPO_DOCUMENT,
)
from app.interfaces.llm import LLMClient
from app.interfaces.tool import ToolCallResult
from app.interfaces.trace import TraceBudgetSnapshot, TraceEvent, TraceSink
from app.services.llm_factory import DailyQuotaExhaustedError, GeminiResponseError
from app.services.llm_guard import (
    SensitiveDataBlockedError,
    estimate_tokens,
    prepare_outbound_excerpt,
)
from app.services.run_persistence import ExcerptWindow
from app.tools.registry import ToolRegistry
from app.tools.scope_guard import ToolScopeContext

# (tool_name, args, result) -> further calls to append to the queue.
PlanFollowup = Callable[[str, dict[str, Any], ToolCallResult], list[tuple[str, dict[str, Any]]]]


class InvestigationResult(BaseModel):
    run_id: str
    state: RunState
    termination_reason: str | None = None
    events: list[ExtractedEvent] = Field(default_factory=list)
    verification: SemanticVerificationOutput | None = None
    iterations_used: int = 0
    tool_calls_used: int = 0
    total_windows: int = 0
    analyzed_windows: int = 0
    failed_windows: int = 0
    skipped_windows: int = 0
    skipped_messages: int = 0
    skipped_reason: str | None = None
    analysis_status_label: str = "전체 분석 완료"
    succeeded_evidence_ids: list[str] = Field(default_factory=list)
    # TC-55: persistence re-judges the summary claim from stored events; keep the conflict flag.
    has_conflict: bool = False


def cited_source_groups(events: list[ExtractedEvent], *, has_code_evidence: bool) -> set[str]:
    """TC-28 source groups of locators cited by extracted events (TC-49).

    `log:` locators are conversation log; `doc:`/`instr:` are repository documents; any other
    (code) locator counts as git code only when a code tool actually succeeded in this run.
    The persisted claim is re-checked against its linked evidence afterwards.
    """
    groups: set[str] = set()
    for ev in events:
        for loc in ev.evidence_locators:
            if loc.startswith("log:"):
                groups.add(SOURCE_GROUP_CONVERSATION_LOG)
            elif loc.startswith(("doc:", "instr:")):
                groups.add(SOURCE_GROUP_REPO_DOCUMENT)
            elif has_code_evidence and loc and loc != "unlinked":
                groups.add(SOURCE_GROUP_GIT_CODE)
    return groups


def run_investigation(
    *,
    ctx: ToolScopeContext,
    llm_client: LLMClient,
    registry: ToolRegistry,
    trace_sink: TraceSink,
    masked_log_excerpt: str,
    run_id: str | None = None,
    budget: ExecutionBudget | None = None,
    planned_tool_calls: list[tuple[str, dict[str, Any]]] | None = None,
    plan_followup: PlanFollowup | None = None,
    has_conflict: bool = False,
    excerpt_windows: list[ExcerptWindow] | None = None,
    max_extraction_calls: int = 1,
    before_extraction_call: Callable[[], str | None] | None = None,
) -> InvestigationResult:
    """Execute bounded dynamic investigation loop with TraceSink and abstention."""
    run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
    tracker = BudgetTracker(budget or ExecutionBudget())
    state: RunState = transition_state("queued", "running")

    def _snapshot() -> TraceBudgetSnapshot:
        return TraceBudgetSnapshot(
            tool_calls_used=tracker.tool_calls,
            tool_calls_limit=tracker.budget.max_tool_calls,
            tokens_used=tracker.tokens_used,
            tokens_limit=tracker.budget.max_tokens,
        )

    trace_sink.emit(
        TraceEvent(
            trace_id=run_id,
            span_id=f"sp-{uuid.uuid4().hex[:8]}",
            project_id=ctx.project_id,
            step="goal_init",
            result_status="success",
            budget=_snapshot(),
        )
    )

    has_code_evidence = False
    # Calls may be appended by plan_followup (ADR-017 deterministic plan) based on earlier
    # results; every queued call still passes budget, duplicate, allowlist and scope checks.
    queue: deque[tuple[str, dict[str, Any]]] = deque(planned_tool_calls or [])
    while queue:
        tool_name, args = queue.popleft()
        if reason := tracker.check_can_continue():
            trace_sink.emit(
                TraceEvent(
                    trace_id=run_id,
                    span_id=f"sp-{uuid.uuid4().hex[:8]}",
                    project_id=ctx.project_id,
                    step="tool_call",
                    tool_name=tool_name,
                    result_status="budget_stop",
                    budget=_snapshot(),
                )
            )
            state = transition_state(state, "partial")
            trace_sink.emit(
                TraceEvent(
                    trace_id=run_id,
                    span_id=f"sp-{uuid.uuid4().hex[:8]}",
                    project_id=ctx.project_id,
                    step="terminate",
                    result_status="budget_stop",
                    budget=_snapshot(),
                    error_code=reason,
                )
            )
            return InvestigationResult(
                run_id=run_id,
                state=state,
                termination_reason=reason,
                iterations_used=tracker.iterations,
                tool_calls_used=tracker.tool_calls,
            )

        if tracker.is_duplicate_call(tool_name, args):
            continue
        tracker.tool_calls += 1
        res = registry.execute(
            ctx=ctx,
            trace_id=run_id,
            tool_name=tool_name,
            args=args,
            budget=_snapshot(),
        )
        if res.status == "success" and tool_name in {"read_code", "get_git_diff"}:
            has_code_evidence = True
        if plan_followup is not None:
            queue.extend(plan_followup(tool_name, args, res))

    if reason := tracker.check_can_continue():
        state = transition_state(state, "partial")
        return InvestigationResult(
            run_id=run_id,
            state=state,
            termination_reason=reason,
            iterations_used=tracker.iterations,
            tool_calls_used=tracker.tool_calls,
        )

    if excerpt_windows is None:
        windows = (
            [ExcerptWindow(excerpt=masked_log_excerpt, message_count=1)]
            if masked_log_excerpt
            else []
        )
    else:
        windows = excerpt_windows

    total_windows = len(windows)
    analyzed_windows = 0
    failed_windows = 0
    skipped_windows = 0
    skipped_messages = 0
    skipped_reason: str | None = None
    merged_events: list[ExtractedEvent] = []
    succeeded_evidence_ids: list[str] = []

    for idx, win in enumerate(windows):
        if analyzed_windows + failed_windows >= max_extraction_calls:
            skipped_windows = total_windows - idx
            skipped_messages = sum(w.message_count for w in windows[idx:])
            skipped_reason = (
                f"실행당 최대 추출 호출 상한({max_extraction_calls}회)에 도달해 "
                "남은 창을 건너뛰었습니다."
            )
            trace_sink.emit(
                TraceEvent(
                    trace_id=run_id,
                    span_id=f"sp-{uuid.uuid4().hex[:8]}",
                    project_id=ctx.project_id,
                    step="llm_call",
                    result_status="budget_stop",
                    budget=_snapshot(),
                    error_code="MAX_EXTRACTION_CALLS_REACHED",
                )
            )
            break

        # Preflight outbound guard BEFORE consuming any quota or calling the LLM.
        llm_ctx = getattr(llm_client, "_context", None)
        try:
            safe_win_excerpt = prepare_outbound_excerpt(
                win.excerpt,
                is_real_project_data=bool(getattr(llm_ctx, "is_real_project_data", False)),
                external_transfer_consent=bool(getattr(llm_ctx, "external_transfer_consent", True)),
                redaction_file=getattr(llm_ctx, "redaction_file", None),
                max_chars=int(getattr(llm_ctx, "max_excerpt_chars", 4000)),
                max_tokens=getattr(llm_ctx, "max_excerpt_tokens", None),
            )
        except SensitiveDataBlockedError:
            trace_sink.emit(
                TraceEvent(
                    trace_id=run_id,
                    span_id=f"sp-{uuid.uuid4().hex[:8]}",
                    project_id=ctx.project_id,
                    step="llm_call",
                    result_status="blocked",
                    budget=_snapshot(),
                    safe_args={
                        "window_index": idx,
                        "chars": len(win.excerpt),
                        "estimated_tokens": estimate_tokens(win.excerpt),
                    },
                    error_code="OUTBOUND_BLOCKED",
                )
            )
            raise

        win_metrics = {
            "window_index": idx,
            "chars": len(safe_win_excerpt),
            "estimated_tokens": estimate_tokens(safe_win_excerpt),
        }

        if before_extraction_call is not None:
            quota_reason = before_extraction_call()
            if quota_reason is not None:
                skipped_windows = total_windows - idx
                skipped_messages = sum(w.message_count for w in windows[idx:])
                skipped_reason = quota_reason
                trace_sink.emit(
                    TraceEvent(
                        trace_id=run_id,
                        span_id=f"sp-{uuid.uuid4().hex[:8]}",
                        project_id=ctx.project_id,
                        step="llm_call",
                        result_status="budget_stop",
                        budget=_snapshot(),
                        safe_args=win_metrics,
                        error_code="DAILY_LIMIT_EXCEEDED",
                    )
                )
                break

        tracker.iterations += 1
        try:
            extracted = extract_events_structured(llm_client, masked_excerpt=safe_win_excerpt)
            merged_events.extend(extracted.events)
            succeeded_evidence_ids.extend(win.evidence_ids)
            analyzed_windows += 1
            trace_sink.emit(
                TraceEvent(
                    trace_id=run_id,
                    span_id=f"sp-{uuid.uuid4().hex[:8]}",
                    project_id=ctx.project_id,
                    step="llm_call",
                    result_status="success",
                    budget=_snapshot(),
                    safe_args=win_metrics,
                )
            )
        except DailyQuotaExhaustedError:
            skipped_windows = total_windows - idx
            skipped_messages = sum(w.message_count for w in windows[idx:])
            skipped_reason = "외부 LLM 일일 무료 할당량이 소진되어 남은 창을 건너뛰었습니다."
            trace_sink.emit(
                TraceEvent(
                    trace_id=run_id,
                    span_id=f"sp-{uuid.uuid4().hex[:8]}",
                    project_id=ctx.project_id,
                    step="llm_call",
                    result_status="budget_stop",
                    budget=_snapshot(),
                    error_code="DAILY_QUOTA_EXHAUSTED",
                )
            )
            break
        except SensitiveDataBlockedError:
            raise
        except (EventExtractionError, GeminiResponseError, TimeoutError) as exc:
            failed_windows += 1
            err_code = getattr(exc, "error_code", type(exc).__name__)
            trace_sink.emit(
                TraceEvent(
                    trace_id=run_id,
                    span_id=f"sp-{uuid.uuid4().hex[:8]}",
                    project_id=ctx.project_id,
                    step="llm_call",
                    result_status="error",
                    budget=_snapshot(),
                    error_code=str(err_code)[:64],
                )
            )
            continue

    if total_windows > 0 and analyzed_windows == 0 and failed_windows > 0:
        state = transition_state(state, "failed")
        trace_sink.emit(
            TraceEvent(
                trace_id=run_id,
                span_id=f"sp-{uuid.uuid4().hex[:8]}",
                project_id=ctx.project_id,
                step="terminate",
                result_status="error",
                budget=_snapshot(),
                error_code="ALL_WINDOWS_FAILED",
            )
        )
        return InvestigationResult(
            run_id=run_id,
            state=state,
            termination_reason="all_windows_failed",
            events=[],
            verification=None,
            iterations_used=tracker.iterations,
            tool_calls_used=tracker.tool_calls,
            total_windows=total_windows,
            analyzed_windows=analyzed_windows,
            failed_windows=failed_windows,
            skipped_windows=skipped_windows,
            skipped_messages=skipped_messages,
            skipped_reason=skipped_reason,
            analysis_status_label="실패",
        )

    state = transition_state(state, "verifying")
    verification = verify_claim_semantics(
        events=merged_events,
        has_code_or_test_evidence=has_code_evidence,
        source_groups=cited_source_groups(merged_events, has_code_evidence=has_code_evidence),
        has_conflict=has_conflict,
    )

    if total_windows == 0:
        analysis_status_label = "분석 대상 로그 없음"
    elif skipped_windows > 0 or failed_windows > 0:
        analysis_status_label = "부분 분석 완료 (미분석 구간 있음)"
    else:
        analysis_status_label = "전체 분석 완료"

    if verification.verification_status == "UNDETERMINED":
        state = transition_state(state, "awaiting_review")
        termination = "awaiting_human_review"
    else:
        state = transition_state(state, "completed")
        termination = "completed"

    trace_sink.emit(
        TraceEvent(
            trace_id=run_id,
            span_id=f"sp-{uuid.uuid4().hex[:8]}",
            project_id=ctx.project_id,
            step="terminate",
            result_status="success",
            budget=_snapshot(),
        )
    )
    return InvestigationResult(
        run_id=run_id,
        state=state,
        termination_reason=termination,
        events=merged_events,
        verification=verification,
        iterations_used=tracker.iterations,
        tool_calls_used=tracker.tool_calls,
        total_windows=total_windows,
        analyzed_windows=analyzed_windows,
        failed_windows=failed_windows,
        skipped_windows=skipped_windows,
        skipped_messages=skipped_messages,
        skipped_reason=skipped_reason,
        analysis_status_label=analysis_status_label,
        succeeded_evidence_ids=succeeded_evidence_ids,
        has_conflict=has_conflict,
    )
