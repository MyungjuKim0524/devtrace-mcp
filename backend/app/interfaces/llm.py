"""LLM client interface boundary (D-014, ADR-014)."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field


class TokenUsage(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    thoughts_tokens: int = Field(default=0, ge=0)


class LLMRequest(BaseModel):
    prompt_version: str
    system_prompt: str
    user_prompt: str
    response_schema: dict[str, Any] | None = None
    max_tokens: int = Field(default=1024, ge=1, le=16384)


class LLMResponse(BaseModel):
    model_version: str
    content: str
    parsed: dict[str, Any] | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)


class LLMClient(Protocol):
    def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute a structured or text generation call within budget."""
        ...
