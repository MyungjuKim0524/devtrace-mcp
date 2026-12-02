"""Execution Trace interface and event schema (AGENT_HARNESS.md §실행 Trace 계약)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, field_validator

from app.security.masking import mask_sensitive_text

TraceStep = Literal[
    "goal_init",
    "context",
    "plan",
    "tool_call",
    "llm_call",
    "verify",
    "review_wait",
    "terminate",
]

TraceResultStatus = Literal[
    "success",
    "retry",
    "fallback",
    "blocked",
    "budget_stop",
    "error",
]


class TraceBudgetSnapshot(BaseModel):
    tool_calls_used: int = Field(default=0, ge=0)
    tool_calls_limit: int = Field(default=15, ge=1)
    tokens_used: int = Field(default=0, ge=0)
    tokens_limit: int | None = Field(default=None, ge=0)


class TraceUsage(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


class TraceEvent(BaseModel):
    """Single-line JSONL execution trace event."""

    ts: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    project_id: str
    step: TraceStep
    tool_name: str | None = None
    model_version: str | None = None
    prompt_version: str | None = None
    safe_args: dict[str, Any] = Field(default_factory=dict)
    result_status: TraceResultStatus
    attempt: int = Field(default=1, ge=1)
    latency_ms: int = Field(default=0, ge=0)
    usage: TraceUsage | None = None
    budget: TraceBudgetSnapshot = Field(default_factory=TraceBudgetSnapshot)
    evidence_refs: list[str] = Field(default_factory=list)
    error_code: str | None = None
    error_detail: str | None = None

    @field_validator("safe_args")
    @classmethod
    def sanitize_safe_args(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Recursively mask sensitive strings and truncate to 200 chars.

        TODO(T01-11): Enforce per-tool field allowlist via ToolRegistry.
        """
        return _sanitize_recursive(value)

    @field_validator("error_detail")
    @classmethod
    def sanitize_error_detail(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return mask_sensitive_text(value)[:300]


def _sanitize_recursive(obj: Any) -> Any:
    if isinstance(obj, str):
        return mask_sensitive_text(obj)[:200]
    if isinstance(obj, list):
        return [_sanitize_recursive(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_recursive(v) for k, v in obj.items()}
    return obj


class TraceSink(Protocol):
    def emit(self, event: TraceEvent) -> None:
        """Persist or forward a masked trace event without interrupting execution."""
        ...
