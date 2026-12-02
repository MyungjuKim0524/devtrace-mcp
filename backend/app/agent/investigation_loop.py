"""Dynamic bounded investigation loop with TraceSink and semantic verification (T01-16)."""

from __future__ import annotations

import uuid
from collections import deque
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from app.agent.event_extractor import ExtractedEvent, extract_events_structured
from app.agent.harness import BudgetTracker, ExecutionBudget, RunState, transition_state
from app.agent.semantic_verifier import SemanticVerificationOutput, verify_claim_semantics
from app.interfaces.llm import LLMClient
from app.interfaces.tool import ToolCallResult
from app.interfaces.trace import TraceBudgetSnapshot, TraceEvent, TraceSink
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

    tracker.iterations += 1
    extracted = extract_events_structured(llm_client, masked_excerpt=masked_log_excerpt)

    state = transition_state(state, "verifying")
    verification = verify_claim_semantics(
        events=extracted.events,
        has_code_or_test_evidence=has_code_evidence,
        has_conflict=has_conflict,
    )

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
        events=extracted.events,
        verification=verification,
        iterations_used=tracker.iterations,
        tool_calls_used=tracker.tool_calls,
    )
