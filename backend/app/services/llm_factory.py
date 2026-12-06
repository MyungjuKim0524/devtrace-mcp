"""Single unified LLM gateway factory and OutboundPolicyLLMClient wrapper."""

from __future__ import annotations

from pathlib import Path

import httpx
from pydantic import BaseModel

from app.core.config import Settings
from app.interfaces.llm import LLMClient, LLMRequest, LLMResponse, TokenUsage
from app.services.gemini_client import (
    DailyQuotaExhaustedError,
    GeminiFreeLLMClient,
    GeminiResponseError,
)
from app.services.llm_guard import prepare_outbound_excerpt

__all__ = [
    "ContestProfileLLMDisabledError",
    "DailyQuotaExhaustedError",
    "GeminiResponseError",
    "LLMProjectContext",
    "OutboundPolicyLLMClient",
    "build_llm_client",
]


class LLMProjectContext(BaseModel):
    is_real_project_data: bool = False
    external_transfer_consent: bool = False
    redaction_file: Path | None = None
    max_excerpt_chars: int = 4000
    max_excerpt_tokens: int | None = None


class ContestProfileLLMDisabledError(RuntimeError):
    """Raised when build_llm_client is invoked under the contest deployment profile."""


class _MockDefaultLLMClient:
    def generate(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(
            model_version="mock-1",
            content='{"prompt_version":"extract_events.v1","events":[]}',
            usage=TokenUsage(input_tokens=1, output_tokens=1),
        )


class OutboundPolicyLLMClient:
    """Enforces consent, masking, redaction words, excerpt cap, and secret re-check on all calls."""

    def __init__(self, inner: LLMClient, context: LLMProjectContext) -> None:
        self._inner = inner
        self._context = context

    def generate(self, request: LLMRequest) -> LLMResponse:
        safe_system = prepare_outbound_excerpt(
            request.system_prompt,
            is_real_project_data=self._context.is_real_project_data,
            external_transfer_consent=self._context.external_transfer_consent,
            redaction_file=self._context.redaction_file,
            max_chars=self._context.max_excerpt_chars,
            max_tokens=self._context.max_excerpt_tokens,
        )
        safe_user = prepare_outbound_excerpt(
            request.user_prompt,
            is_real_project_data=self._context.is_real_project_data,
            external_transfer_consent=self._context.external_transfer_consent,
            redaction_file=self._context.redaction_file,
            max_chars=self._context.max_excerpt_chars,
            max_tokens=self._context.max_excerpt_tokens,
        )
        sanitized_request = request.model_copy(
            update={"system_prompt": safe_system, "user_prompt": safe_user}
        )
        return self._inner.generate(sanitized_request)


def build_llm_client(
    settings: Settings,
    context: LLMProjectContext | None = None,
    *,
    inner_override: LLMClient | None = None,
    gemini_transport: httpx.BaseTransport | None = None,
) -> OutboundPolicyLLMClient:
    """Single factory for selecting llm_provider and wrapping with OutboundPolicyLLMClient."""
    if settings.profile == "contest":
        if not (
            settings.contest_llm_enabled
            and settings.llm_provider == "gemini_free"
            and bool(settings.llm_api_key.strip())
        ):
            raise ContestProfileLLMDisabledError(
                "LLM client is disabled in contest profile (ADR-016)."
            )

    ctx = context or LLMProjectContext(redaction_file=settings.redaction_file)

    if inner_override is not None:
        return OutboundPolicyLLMClient(inner_override, ctx)

    if settings.llm_provider == "mock":
        return OutboundPolicyLLMClient(_MockDefaultLLMClient(), ctx)

    if settings.llm_provider == "gemini_free":
        gemini = GeminiFreeLLMClient(
            api_key=settings.llm_api_key,
            model_id=settings.gemini_model,
            max_retries=settings.max_tool_retries,
            transport=gemini_transport,
        )
        return OutboundPolicyLLMClient(gemini, ctx)

    raise NotImplementedError("Contest LLM provider is blocked pending O-02a/O-02b.")
