"""Agent harness state machine, execution budget, and duplicate call guard (T01-15)."""

from __future__ import annotations

import json
import time
from typing import Any, Literal

from pydantic import BaseModel, Field

RunState = Literal[
    "queued",
    "running",
    "verifying",
    "awaiting_review",
    "partial",
    "completed",
    "failed",
]

ALLOWED_TRANSITIONS: dict[RunState, frozenset[RunState]] = {
    "queued": frozenset({"running", "failed"}),
    "running": frozenset({"verifying", "awaiting_review", "partial", "completed", "failed"}),
    "verifying": frozenset({"running", "awaiting_review", "partial", "completed", "failed"}),
    "awaiting_review": frozenset({"running", "partial", "failed"}),
    "partial": frozenset(),
    "completed": frozenset(),
    "failed": frozenset(),
}


class InvalidStateTransitionError(ValueError):
    """Raised when an illegal run state transition is attempted."""


class ExecutionBudget(BaseModel):
    max_iterations: int = Field(default=8, ge=1)
    max_tool_calls: int = Field(default=15, ge=1)
    max_wall_time_seconds: int = Field(default=120, ge=1)
    max_tool_retries: int = Field(default=2, ge=0)
    max_tokens: int | None = Field(default=None, ge=1)


class BudgetTracker:
    """Tracks run iterations, tool calls, tokens, wall time, and duplicate tool calls."""

    def __init__(self, budget: ExecutionBudget, *, start_time: float | None = None) -> None:
        self.budget = budget
        self.iterations: int = 0
        self.tool_calls: int = 0
        self.tokens_used: int = 0
        self._start_time = start_time if start_time is not None else time.monotonic()
        self._seen_calls: set[str] = set()

    def check_can_continue(self, *, now: float | None = None) -> str | None:
        """Return termination_reason if budget exhausted, else None."""
        current = now if now is not None else time.monotonic()
        if self.iterations >= self.budget.max_iterations:
            return "budget_exhausted"
        if self.tool_calls >= self.budget.max_tool_calls:
            return "budget_exhausted"
        if (current - self._start_time) >= self.budget.max_wall_time_seconds:
            return "budget_exhausted"
        if self.budget.max_tokens is not None and self.tokens_used >= self.budget.max_tokens:
            return "budget_exhausted"
        return None

    def is_duplicate_call(self, tool_name: str, args: dict[str, Any]) -> bool:
        key = f"{tool_name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
        if key in self._seen_calls:
            return True
        self._seen_calls.add(key)
        return False


def transition_state(current: RunState, target: RunState) -> RunState:
    if target not in ALLOWED_TRANSITIONS[current]:
        raise InvalidStateTransitionError(f"Cannot transition from {current} to {target}")
    return target
