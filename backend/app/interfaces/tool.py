"""Tool adapter interface boundary (MCP_TOOLS.md, SECURITY.md)."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field


class ToolSpec(BaseModel):
    name: str
    read_only: bool = True
    allowed_args: list[str] = Field(default_factory=list)


class ToolCallResult(BaseModel):
    tool_name: str
    status: str
    data: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int = Field(default=0, ge=0)
    error_code: str | None = None


class ToolAdapter(Protocol):
    def call(self, tool_name: str, args: dict[str, Any]) -> ToolCallResult:
        """Invoke an allowlisted read-only tool."""
        ...
