"""ToolRegistry with P0 allowlist, per-tool safe_args filtering (O-17), and TraceSink."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from typing import Any

from app.interfaces.tool import ToolCallResult, ToolSpec
from app.interfaces.trace import TraceBudgetSnapshot, TraceEvent, TraceSink
from app.tools.scope_guard import ToolScopeContext, ToolScopeError

ToolHandler = Callable[[ToolScopeContext, dict[str, Any]], dict[str, Any]]


class _RegisteredTool:
    def __init__(self, spec: ToolSpec, handler: ToolHandler) -> None:
        self.spec = spec
        self.handler = handler


class ToolRegistry:
    """Enforces read-only P0 tool allowlist, per-tool safe_args allowlist, and TraceSink."""

    def __init__(self, trace_sink: TraceSink | None = None) -> None:
        self._tools: dict[str, _RegisteredTool] = {}
        self._trace_sink = trace_sink

    def register(self, spec: ToolSpec, handler: ToolHandler) -> None:
        if not spec.read_only:
            raise ValueError(f"Only read-only tools may be registered in V1.0: {spec.name}")
        self._tools[spec.name] = _RegisteredTool(spec, handler)

    def list_specs(self) -> list[ToolSpec]:
        return [entry.spec for entry in self._tools.values()]

    def filter_safe_args(self, tool_name: str, raw_args: dict[str, Any]) -> dict[str, Any]:
        """Keep only tool-specific allowlisted arg keys for TraceSink (closes O-17)."""
        entry = self._tools.get(tool_name)
        if entry is None:
            return {}
        allowed = set(entry.spec.allowed_args)
        return {k: v for k, v in raw_args.items() if k in allowed}

    def execute(
        self,
        *,
        ctx: ToolScopeContext,
        trace_id: str,
        tool_name: str,
        args: dict[str, Any],
        budget: TraceBudgetSnapshot | None = None,
    ) -> ToolCallResult:
        started = time.perf_counter()
        span_id = f"sp-{uuid.uuid4().hex[:8]}"
        safe_args = self.filter_safe_args(tool_name, args)

        entry = self._tools.get(tool_name)
        if entry is None:
            latency = int((time.perf_counter() - started) * 1000)
            self._emit(
                trace_id=trace_id,
                span_id=span_id,
                project_id=ctx.project_id,
                tool_name=tool_name,
                safe_args={},
                result_status="blocked",
                latency_ms=latency,
                budget=budget,
                error_code="TOOL_NOT_ALLOWED",
                error_detail=f"Tool '{tool_name}' is not in allowlist.",
            )
            return ToolCallResult(
                tool_name=tool_name,
                status="blocked",
                latency_ms=latency,
                error_code="TOOL_NOT_ALLOWED",
            )

        try:
            data = entry.handler(ctx, args)
            latency = int((time.perf_counter() - started) * 1000)
            self._emit(
                trace_id=trace_id,
                span_id=span_id,
                project_id=ctx.project_id,
                tool_name=tool_name,
                safe_args=safe_args,
                result_status="success",
                latency_ms=latency,
                budget=budget,
            )
            return ToolCallResult(
                tool_name=tool_name, status="success", data=data, latency_ms=latency
            )
        except ToolScopeError as exc:
            latency = int((time.perf_counter() - started) * 1000)
            self._emit(
                trace_id=trace_id,
                span_id=span_id,
                project_id=ctx.project_id,
                tool_name=tool_name,
                safe_args=safe_args,
                result_status="blocked",
                latency_ms=latency,
                budget=budget,
                error_code="SCOPE_BLOCKED",
                error_detail=str(exc),
            )
            return ToolCallResult(
                tool_name=tool_name,
                status="blocked",
                latency_ms=latency,
                error_code="SCOPE_BLOCKED",
            )
        except Exception as exc:  # noqa: BLE001
            latency = int((time.perf_counter() - started) * 1000)
            self._emit(
                trace_id=trace_id,
                span_id=span_id,
                project_id=ctx.project_id,
                tool_name=tool_name,
                safe_args=safe_args,
                result_status="error",
                latency_ms=latency,
                budget=budget,
                error_code=type(exc).__name__,
                error_detail=str(exc),
            )
            return ToolCallResult(
                tool_name=tool_name,
                status="error",
                latency_ms=latency,
                error_code=type(exc).__name__,
            )

    def _emit(
        self,
        *,
        trace_id: str,
        span_id: str,
        project_id: str,
        tool_name: str,
        safe_args: dict[str, Any],
        result_status: str,
        latency_ms: int,
        budget: TraceBudgetSnapshot | None,
        error_code: str | None = None,
        error_detail: str | None = None,
    ) -> None:
        if self._trace_sink is None:
            return
        self._trace_sink.emit(
            TraceEvent(
                trace_id=trace_id,
                span_id=span_id,
                project_id=project_id,
                step="tool_call",
                tool_name=tool_name,
                safe_args=safe_args,
                result_status=result_status,  # type: ignore[arg-type]
                latency_ms=latency_ms,
                budget=budget or TraceBudgetSnapshot(),
                error_code=error_code,
                error_detail=error_detail,
            )
        )
